#!/usr/bin/env python3
"""Compute record-level background-averaged IH for 10 locked G2F HSS pairs.

The HSS pairs, checkpoint, 25-point quadrature, environment reference, seed,
and 128-material genotype background are locked.  This is an attribution-only
environment shard; it does not rerun HSS, bootstrap, permutations, or training.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from attribution_common import iter_sample_batches, load_model, load_samples_frame  # noqa: E402
from g2f_fig5_common_v38 import (  # noqa: E402
    BACKGROUND_N, EXPECTED_ENVIRONMENTS, EXPECTED_MATERIALS, EXPECTED_RECORDS,
    EXPECTED_SNPS, QUADRATURE_POINTS, REVISION, SEED, array_sha256, base_dir,
    file_sha256, integrated_hessians_background, load_backgrounds, load_selection,
    output_dir, recover_dosage, validate_gxe_against_hss, write_json,
)


def valid_chunk(
    path: Path, indices: np.ndarray, selected_snps: np.ndarray,
    selected_factors: np.ndarray, background_hash: str, checkpoint_hash: str,
    quadrature_points: int,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            return (
                np.array_equal(saved["sample_indices"], indices)
                and np.array_equal(saved["selected_snp_indices"], selected_snps)
                and np.array_equal(saved["selected_factor_indices"], selected_factors)
                and saved["signed_ih_pairs"].shape == (len(indices), len(selected_snps))
                and saved["genotype_012"].shape == (len(indices), len(selected_snps))
                and str(saved["background_sha256"].item()) == background_hash
                and str(saved["checkpoint_sha256"].item()) == checkpoint_hash
                and int(saved["quadrature_points"].item()) == int(quadrature_points)
                and str(saved["revision"].item()) == REVISION
            )
    except Exception:
        return False


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    frame.to_csv(
        temporary, index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--env-index", type=int, required=True)
    parser.add_argument("--selection-csv", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--background-n", type=int, default=BACKGROUND_N)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--quadrature-points", type=int, default=QUADRATURE_POINTS)
    parser.add_argument("--record-batch-size", type=int, default=1)
    parser.add_argument("--background-batch-size", type=int, default=4)
    parser.add_argument("--smoke-records", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 0 <= int(args.env_index) < EXPECTED_ENVIRONMENTS:
        raise ValueError("env-index must be 0..23")
    if not 25 <= int(args.quadrature_points) <= 50:
        raise ValueError("production IH requires 25-50 quadrature points")
    if min(args.background_n, args.record_batch_size, args.background_batch_size) <= 0:
        raise ValueError("background and batch sizes must be positive")
    root = args.root.resolve()
    out = (args.output_dir or output_dir(root)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    chunk_dir = out / "ih_chunks" / f"env_{int(args.env_index):02d}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    selection = load_selection(root, args.selection_csv)
    pairs = validate_gxe_against_hss(root, selection)
    selected_snps = pairs["snp_index"].to_numpy(np.int64)
    unique_factors = np.unique(pairs["environment_factor_index"].to_numpy(np.int64))
    factor_lookup = {int(value): i for i, value in enumerate(unique_factors.tolist())}
    pair_factor_local = torch.as_tensor(
        [factor_lookup[int(value)] for value in pairs["environment_factor_index"]],
        dtype=torch.long,
    )

    ctx = load_model("g2f_ft", root, base_dir(root), smooth_dominance=True)
    frame = load_samples_frame("g2f_ft", root, base_dir(root)).reset_index(drop=True)
    profile = (
        len(frame), frame["cluster_id"].astype(str).nunique(),
        frame["env_index"].nunique(), int(ctx["assembly"]["n_snps"]),
    )
    if profile != (EXPECTED_RECORDS, EXPECTED_MATERIALS, EXPECTED_ENVIRONMENTS, EXPECTED_SNPS):
        raise ValueError(f"locked G2F profile changed: {profile}")
    if not frame["partition"].astype(str).eq("full_train").all():
        raise ValueError("record IH requires the locked full-data refit")
    factor_names = [str(value) for value in ctx["env_feature_names"]]
    for row in pairs.itertuples(index=False):
        if factor_names[int(row.environment_factor_index)] != str(row.environment_factor):
            raise ValueError(f"environment factor order changed for {row.snp_alias}")

    backgrounds, background_indices, background_frame = load_backgrounds(
        root, ctx, frame, int(args.background_n), int(args.seed),
    )
    background_hash = array_sha256(background_indices)
    background_path = out / "G2F_Fig5_background_materials_v38.csv"
    if not background_path.exists():
        temporary = background_path.with_name(f".{background_path.name}.tmp.{os.getpid()}")
        background_frame.to_csv(temporary, index=False)
        try:
            os.replace(temporary, background_path)
        except FileNotFoundError:
            pass
    checkpoint = Path(ctx["assembly"]["checkpoint"])
    checkpoint_hash = file_sha256(checkpoint)
    env_ref = np.asarray(ctx["assembly"]["env_ref"], dtype=np.float32)
    indices = np.flatnonzero(
        frame["env_index"].to_numpy(np.int64) == int(args.env_index)
    ).astype(np.int64)
    if args.smoke_records:
        indices = indices[: min(int(args.smoke_records), len(indices))]
    if not len(indices):
        raise ValueError(f"environment {args.env_index} has no records")

    chunks: list[Path] = []
    processed = 0
    for batch in iter_sample_batches(
        "g2f_ft", root, indices, batch_size=int(args.record_batch_size),
        res_dir=base_dir(root), ctx=ctx,
    ):
        chosen = np.asarray(batch["sample_idx"], dtype=np.int64)
        chunk = chunk_dir / f"records_{int(chosen[0]):05d}_{int(chosen[-1]) + 1:05d}.npz"
        chunks.append(chunk)
        if not args.force and valid_chunk(
            chunk, chosen, selected_snps, unique_factors, background_hash,
            checkpoint_hash, int(args.quadrature_points),
        ):
            processed += len(chosen)
            continue
        foreground = batch["x_std"]
        environment = batch["env"]
        missing = batch["missing_mask"]
        genotype = recover_dosage(
            foreground, missing, selected_snps, ctx["snp_mean"], ctx["snp_std"],
        )
        accumulator = np.zeros((len(chosen), len(selected_snps)), dtype=np.float64)
        used = 0
        for bg_start in range(0, len(backgrounds), int(args.background_batch_size)):
            bg = backgrounds[bg_start : bg_start + int(args.background_batch_size)]
            n_bg = len(bg)
            foreground_rep = foreground.repeat_interleave(n_bg, dim=0)
            environment_rep = environment.repeat_interleave(n_bg, dim=0)
            baseline_rep = torch.as_tensor(
                np.tile(bg, (len(chosen), 1)), device=ctx["device"],
            )
            missing_rep = (
                None if missing is None else missing.repeat_interleave(n_bg, dim=0)
            )
            cube = integrated_hessians_background(
                ctx["model"], foreground_rep, environment_rep, baseline_rep,
                selected_snps, env_ref, factor_indices=unique_factors,
                n_quad=int(args.quadrature_points), missing_mask=missing_rep,
            )
            pair_factor_device = pair_factor_local.to(cube.device)
            pair_snp_device = torch.arange(len(selected_snps), device=cube.device)
            values = cube[:, pair_snp_device, pair_factor_device]
            values = values.reshape(len(chosen), n_bg, len(selected_snps))
            accumulator += values.detach().cpu().numpy().sum(axis=1)
            used += n_bg
            del cube, values, foreground_rep, environment_rep, baseline_rep
        if used != int(args.background_n):
            raise RuntimeError(f"used {used} backgrounds, expected {args.background_n}")
        signed = (accumulator / float(used)).astype(np.float32)
        np.savez_compressed(
            chunk,
            sample_indices=chosen,
            selected_snp_indices=selected_snps,
            selected_factor_indices=unique_factors,
            signed_ih_pairs=signed,
            genotype_012=genotype,
            background_sha256=np.asarray(background_hash),
            checkpoint_sha256=np.asarray(checkpoint_hash),
            quadrature_points=np.asarray(int(args.quadrature_points)),
            revision=np.asarray(REVISION),
        )
        processed += len(chosen)
        print(f"IH env={args.env_index:02d} {processed}/{len(indices)}", flush=True)

    seen: list[np.ndarray] = []
    values: list[np.ndarray] = []
    genotypes: list[np.ndarray] = []
    for path in chunks:
        with np.load(path, allow_pickle=False) as saved:
            seen.append(saved["sample_indices"].copy())
            values.append(saved["signed_ih_pairs"].copy())
            genotypes.append(saved["genotype_012"].copy())
    seen_indices = np.concatenate(seen)
    if not np.array_equal(seen_indices, indices):
        raise RuntimeError("merged IH record order changed")
    signed = np.concatenate(values)
    dosage = np.concatenate(genotypes)
    rows: list[dict[str, object]] = []
    for column, cfg in enumerate(pairs.itertuples(index=False)):
        for local, sample_index in enumerate(indices.tolist()):
            sample = frame.iloc[int(sample_index)]
            rows.append({
                "sample_index": int(sample_index),
                "sample_id": str(sample["sample_id"]),
                "material_id": str(sample["cluster_id"]),
                "environment_id": str(sample["env_label"]),
                "environment_index": int(sample["env_index"]),
                "panel_order": int(cfg.panel_order),
                "snp_index": int(cfg.snp_index),
                "snp_alias": str(cfg.snp_alias),
                "environment_factor_index": int(cfg.environment_factor_index),
                "environment_factor": str(cfg.environment_factor),
                "genotype_012": int(dosage[local, column]),
                "signed_ih": float(signed[local, column]),
                "background_n": int(args.background_n),
                "background_sha256": background_hash,
                "checkpoint_sha256": checkpoint_hash,
                "quadrature_points": int(args.quadrature_points),
            })
    output = out / "ih_shards" / f"G2F_background_IH_env_{int(args.env_index):02d}_v38.csv.gz"
    atomic_csv(pd.DataFrame(rows), output)
    audit = {
        "revision": REVISION,
        "status": "PASS",
        "operation": "background-average record-level IH for locked strict-HSS pairs",
        "training_performed": False,
        "HSS_rerun": False,
        "bootstrap_rerun": False,
        "permutation_rerun": False,
        "environment_index": int(args.env_index),
        "environment_id": str(frame.iloc[int(indices[0])]["env_label"]),
        "n_records": int(len(indices)),
        "n_selected_pairs": int(len(selected_snps)),
        "background_n": int(args.background_n),
        "background_sha256": background_hash,
        "checkpoint_sha256": checkpoint_hash,
        "quadrature_points": int(args.quadrature_points),
        "output": str(output),
    }
    write_json(output.with_suffix("").with_suffix(".audit.json"), audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
