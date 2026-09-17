#!/usr/bin/env python3
"""Export record-level GradientSHAP for four locked G2F FT Top10 SNPs.

The full model and the same deterministic 128-material genotype background as
the completed genome-wide GradientSHAP run are used.  This script is sharded by
environment and does not train the model or rerun HSS/permutations.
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

from attribution_common import load_model, load_samples_frame  # noqa: E402
from g2f_fig5_common_v38 import (  # noqa: E402
    BACKGROUND_N, EXPECTED_ENVIRONMENTS, EXPECTED_MATERIALS, EXPECTED_RECORDS,
    EXPECTED_SNPS, REVISION, SEED, SHAP_NSAMPLES, array_sha256, base_dir,
    file_sha256, load_backgrounds, load_selection, output_dir, recover_dosage,
    write_json,
)
from shap_gradient_attribution import _input_cache, _load_genotype_rows  # noqa: E402


def selected_expected_gradients(
    model: torch.nn.Module,
    foreground: torch.Tensor,
    environment: torch.Tensor,
    backgrounds: np.ndarray,
    selected_indices: np.ndarray,
    *,
    nsamples: int,
    seed: int,
    monte_carlo_batch_size: int,
) -> np.ndarray:
    """Expected Gradients for selected SNPs without materializing 427k gradients.

    This is the GradientSHAP/Expected-Gradients estimator used by the completed
    genome-wide analysis: draw a real genotype background and a uniform path
    position, multiply the selected-feature gradient by foreground-background
    displacement, and average.  Only the four requested derivatives are kept.
    """
    model.eval()
    batch = len(foreground)
    selected = torch.as_tensor(selected_indices, dtype=torch.long, device=foreground.device)
    rng = np.random.default_rng(int(seed))
    background_choices = rng.integers(0, len(backgrounds), size=(batch, int(nsamples)))
    alphas = rng.uniform(0.0, 1.0, size=(batch, int(nsamples))).astype(np.float32)
    total = torch.zeros(batch, len(selected_indices), device=foreground.device)
    for start in range(0, int(nsamples), int(monte_carlo_batch_size)):
        stop = min(start + int(monte_carlo_batch_size), int(nsamples))
        width = stop - start
        chosen = backgrounds[background_choices[:, start:stop].reshape(-1)]
        baseline = torch.as_tensor(chosen, device=foreground.device)
        foreground_rep = foreground.repeat_interleave(width, dim=0)
        environment_rep = environment.repeat_interleave(width, dim=0)
        alpha = torch.as_tensor(alphas[:, start:stop].reshape(-1, 1), device=foreground.device)
        full_path = (baseline + alpha * (foreground_rep - baseline)).detach()
        selected_path = full_path[:, selected].clone().requires_grad_(True)
        x_q = full_path.clone()
        x_q[:, selected] = selected_path
        prediction, _ = model(x_q, environment_rep)
        gradient = torch.autograd.grad(
            prediction, selected_path, grad_outputs=torch.ones_like(prediction),
        )[0]
        displacement = foreground_rep[:, selected] - baseline[:, selected]
        contribution = (gradient * displacement).reshape(batch, width, len(selected_indices))
        total += contribution.sum(dim=1)
        del baseline, foreground_rep, environment_rep, full_path, selected_path, x_q, prediction, gradient
    return (total / float(nsamples)).detach().cpu().numpy().astype(np.float32)


def valid_chunk(
    path: Path, indices: np.ndarray, selected: np.ndarray,
    background_hash: str, checkpoint_hash: str, nsamples: int, seed: int,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            return (
                np.array_equal(saved["sample_indices"], indices)
                and np.array_equal(saved["selected_snp_indices"], selected)
                and saved["signed_gradient_shap"].shape == (len(indices), len(selected))
                and saved["genotype_012"].shape == (len(indices), len(selected))
                and str(saved["background_sha256"].item()) == background_hash
                and str(saved["checkpoint_sha256"].item()) == checkpoint_hash
                and int(saved["nsamples"].item()) == int(nsamples)
                and int(saved["seed"].item()) == int(seed)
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
    parser.add_argument("--nsamples", type=int, default=SHAP_NSAMPLES)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--smoke-records", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 0 <= int(args.env_index) < EXPECTED_ENVIRONMENTS:
        raise ValueError("env-index must be 0..23")
    if min(args.background_n, args.nsamples, args.batch_size) <= 0:
        raise ValueError("background-n, nsamples and batch-size must be positive")
    root = args.root.resolve()
    out = (args.output_dir or output_dir(root)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    chunk_dir = out / "gradientshap_chunks" / f"env_{int(args.env_index):02d}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    selection = load_selection(root, args.selection_csv)
    selected_table = (
        selection.loc[selection["analysis"].eq("first_order_shap")]
        .sort_values("panel_order", kind="stable").reset_index(drop=True)
    )
    selected = selected_table["snp_index"].to_numpy(np.int64)

    ctx = load_model("g2f_ft", root, base_dir(root), smooth_dominance=True)
    frame = load_samples_frame("g2f_ft", root, base_dir(root)).reset_index(drop=True)
    profile = (
        len(frame), frame["cluster_id"].astype(str).nunique(),
        frame["env_index"].nunique(), int(ctx["assembly"]["n_snps"]),
    )
    if profile != (EXPECTED_RECORDS, EXPECTED_MATERIALS, EXPECTED_ENVIRONMENTS, EXPECTED_SNPS):
        raise ValueError(f"locked G2F profile changed: {profile}")
    if not frame["partition"].astype(str).eq("full_train").all():
        raise ValueError("record GradientSHAP requires the locked full-data refit")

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
    indices = np.flatnonzero(
        frame["env_index"].to_numpy(np.int64) == int(args.env_index)
    ).astype(np.int64)
    if args.smoke_records:
        indices = indices[: min(int(args.smoke_records), len(indices))]
    if not len(indices):
        raise ValueError(f"environment {args.env_index} has no records")

    cache = _input_cache("g2f_ft", ctx)
    chunks: list[Path] = []
    for start in range(0, len(indices), int(args.batch_size)):
        chosen = indices[start : start + int(args.batch_size)]
        chunk = chunk_dir / f"records_{int(chosen[0]):05d}_{int(chosen[-1]) + 1:05d}.npz"
        chunks.append(chunk)
        if not args.force and valid_chunk(
            chunk, chosen, selected, background_hash, checkpoint_hash,
            int(args.nsamples), int(args.seed),
        ):
            continue
        x, missing = _load_genotype_rows("g2f_ft", frame, chosen, ctx, cache)
        x_t = torch.as_tensor(x, device=ctx["device"])
        env_t = torch.as_tensor(
            ctx["env_vecs"][np.full(len(chosen), int(args.env_index), dtype=np.int64)],
            device=ctx["device"],
        )
        run_seed = int(args.seed) + int(args.env_index) * 1_000_003 + int(chosen[0])
        selected_values = selected_expected_gradients(
            ctx["model"], x_t, env_t, backgrounds, selected,
            nsamples=int(args.nsamples), seed=run_seed,
            monte_carlo_batch_size=int(args.batch_size),
        )
        if missing is not None:
            selected_missing = np.asarray(missing[:, selected], dtype=bool)
            selected_values[selected_missing] = 0.0
            missing_t = torch.as_tensor(missing, dtype=torch.bool, device=ctx["device"])
        else:
            missing_t = None
        genotype = recover_dosage(
            x_t, missing_t, selected, ctx["snp_mean"], ctx["snp_std"],
        )
        np.savez_compressed(
            chunk,
            sample_indices=chosen,
            selected_snp_indices=selected,
            signed_gradient_shap=selected_values,
            genotype_012=genotype,
            background_sha256=np.asarray(background_hash),
            checkpoint_sha256=np.asarray(checkpoint_hash),
            nsamples=np.asarray(int(args.nsamples)),
            seed=np.asarray(int(args.seed)),
            revision=np.asarray(REVISION),
        )
        print(
            f"GradientSHAP env={args.env_index:02d} {start + len(chosen)}/{len(indices)}",
            flush=True,
        )

    matrices: list[np.ndarray] = []
    genotypes: list[np.ndarray] = []
    seen: list[np.ndarray] = []
    for path in chunks:
        with np.load(path, allow_pickle=False) as saved:
            seen.append(saved["sample_indices"].copy())
            matrices.append(saved["signed_gradient_shap"].copy())
            genotypes.append(saved["genotype_012"].copy())
    seen_indices = np.concatenate(seen)
    if not np.array_equal(seen_indices, indices):
        raise RuntimeError("merged GradientSHAP record order changed")
    values = np.concatenate(matrices)
    dosage = np.concatenate(genotypes)
    rows: list[dict[str, object]] = []
    for column, cfg in enumerate(selected_table.itertuples(index=False)):
        for local, sample_index in enumerate(indices.tolist()):
            sample = frame.iloc[int(sample_index)]
            rows.append({
                "sample_index": int(sample_index),
                "sample_id": str(sample["sample_id"]),
                "material_id": str(sample["cluster_id"]),
                "environment_id": str(sample["env_label"]),
                "environment_index": int(sample["env_index"]),
                "snp_index": int(cfg.snp_index),
                "snp_alias": str(cfg.snp_alias),
                "shap_rank": int(cfg.shap_rank),
                "genotype_012": int(dosage[local, column]),
                "signed_gradient_shap": float(values[local, column]),
                "background_n": int(args.background_n),
                "background_sha256": background_hash,
                "checkpoint_sha256": checkpoint_hash,
                "shap_nsamples": int(args.nsamples),
            })
    output = out / "gradientshap_shards" / f"G2F_record_GradientSHAP_env_{int(args.env_index):02d}_v38.csv.gz"
    atomic_csv(pd.DataFrame(rows), output)
    audit = {
        "revision": REVISION,
        "status": "PASS",
        "operation": "record-level selected-feature Expected Gradients (GradientSHAP estimator)",
        "estimator": "E_background,alpha[(x_i-background_i)*df/dx_i] with alpha~Uniform(0,1)",
        "training_performed": False,
        "HSS_rerun": False,
        "environment_index": int(args.env_index),
        "environment_id": str(frame.iloc[int(indices[0])]["env_label"]),
        "n_records": int(len(indices)),
        "n_selected_snps": int(len(selected)),
        "background_n": int(args.background_n),
        "background_sha256": background_hash,
        "checkpoint_sha256": checkpoint_hash,
        "nsamples": int(args.nsamples),
        "seed": int(args.seed),
        "foreground_and_monte_carlo_batch_size": int(args.batch_size),
        "output": str(output),
    }
    write_json(output.with_suffix("").with_suffix(".audit.json"), audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
