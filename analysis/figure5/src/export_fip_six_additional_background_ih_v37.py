#!/usr/bin/env python3
"""Compute background-averaged record IH only for six additional HSS pairs.

The first four gallery pairs reuse the completed v35 record table.  This script
computes only panel orders 5-10, using exactly the same locked checkpoint,
25-point quadrature, environmental reference, 128 representative real-genotype
backgrounds and seed 3407.  The strict-HSS selection is read, not recomputed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from attribution_common import iter_sample_batches, load_model, load_samples_frame  # noqa: E402
from export_fip_fig5d_background_ih_v35 import (  # noqa: E402
    integrated_hessians_background,
    load_backgrounds,
    material_balanced_summary,
    recover_dosage,
)


REVISION = "2026-09-11-fip-fig5-candidate-gallery-v37-background-ih"
EXPECTED_RECORDS = 1_048
EXPECTED_MATERIALS = 308
EXPECTED_ENVIRONMENTS = 7
EXPECTED_NEW_PAIRS = 6
DEFAULT_BACKGROUND_N = 128
DEFAULT_SEED = 3407


def snp_alias(snp_index: int) -> str:
    return f"SNP{int(snp_index) + 1:05d}"


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_new_pairs(root: Path, explicit: Path | None) -> pd.DataFrame:
    path = explicit or root / "config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv"
    path = path if path.is_absolute() else root / path
    table = pd.read_csv(path, low_memory=False)
    required = {
        "analysis", "panel_order", "compute_group", "snp_index", "snp_alias",
        "environment_factor", "gene_id", "gene_symbol", "function",
        "evidence_level", "evidence_ref", "evidence_summary",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"selection table lacks columns: {sorted(missing)}")
    all_pairs = (
        table.loc[table["analysis"].eq("gxe_ih")]
        .sort_values("panel_order", kind="stable").reset_index(drop=True)
    )
    if len(all_pairs) != 10 or all_pairs["panel_order"].astype(int).tolist() != list(range(1, 11)):
        raise ValueError("configuration must contain ten ordered GxE candidates")
    selected = all_pairs.loc[all_pairs["compute_group"].eq("compute_v37")].copy()
    selected = selected.sort_values("panel_order", kind="stable").reset_index(drop=True)
    if len(selected) != EXPECTED_NEW_PAIRS:
        raise ValueError(f"expected six incremental GxE pairs, found {len(selected)}")
    if selected["panel_order"].astype(int).tolist() != list(range(5, 11)):
        raise ValueError("incremental GxE panel orders must be 5-10")
    selected["snp_index"] = pd.to_numeric(selected["snp_index"], errors="raise").astype(int)
    for row in selected.itertuples(index=False):
        if str(row.snp_alias) != snp_alias(int(row.snp_index)):
            raise ValueError(f"alias/index mismatch: {row.snp_alias} vs {row.snp_index}")
    if selected["snp_index"].duplicated().any():
        raise ValueError("the six incremental GxE pairs must use distinct SNPs")

    candidate_path = (
        root / "results/fip_hgr/biocandidate_dml_v21/"
        "v20_candidates_gene_annotation.csv.gz"
    )
    candidates = pd.read_csv(candidate_path, low_memory=False)
    required_candidate = {
        "flat_index", "snp_index", "environment_factor_index",
        "environment_factor", "material_mean_abs_ih", "material_mean_signed_ih",
        "bootstrap_frequency", "global_label_permutation_p", "pass_all",
    }
    missing = required_candidate - set(candidates.columns)
    if missing:
        raise ValueError(f"strict-HSS table lacks columns: {sorted(missing)}")
    strict = candidates.loc[truthy(candidates["pass_all"])].copy()
    merged_rows: list[dict[str, Any]] = []
    for config in selected.itertuples(index=False):
        hit = strict.loc[
            strict["snp_index"].astype(int).eq(int(config.snp_index))
            & strict["environment_factor"].astype(str).eq(str(config.environment_factor))
        ]
        if len(hit) != 1:
            raise ValueError(
                f"expected one strict-HSS row for {config.snp_alias} × "
                f"{config.environment_factor}; found {len(hit)}"
            )
        old = hit.iloc[0]
        merged_rows.append({
            **config._asdict(),
            "environment_factor_index": int(old["environment_factor_index"]),
            "flat_index": int(old["flat_index"]),
            "selection_material_mean_abs_ih": float(old["material_mean_abs_ih"]),
            "selection_material_mean_signed_ih": float(old["material_mean_signed_ih"]),
            "selection_bootstrap_frequency": float(old["bootstrap_frequency"]),
            "selection_global_label_permutation_p": float(old["global_label_permutation_p"]),
        })
    return pd.DataFrame(merged_rows)


def valid_chunk(
    path: Path, sample_indices: np.ndarray, selected_snps: np.ndarray,
    selected_factors: np.ndarray, background_hash: str, checkpoint_hash: str,
    quadrature_points: int,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            return (
                np.array_equal(saved["sample_indices"], sample_indices)
                and saved["signed_ih_pairs"].shape == (len(sample_indices), EXPECTED_NEW_PAIRS)
                and saved["genotype_012"].shape == (len(sample_indices), EXPECTED_NEW_PAIRS)
                and np.array_equal(saved["selected_snp_indices"], selected_snps)
                and np.array_equal(saved["selected_factor_indices"], selected_factors)
                and str(saved["background_sha256"].item()) == background_hash
                and str(saved["checkpoint_sha256"].item()) == checkpoint_hash
                and int(saved["quadrature_points"].item()) == int(quadrature_points)
                and str(saved["revision"].item()) == REVISION
            )
    except Exception:
        return False


def verify_v35_background(root: Path, indices: np.ndarray) -> None:
    old_path = (
        root / "results/fip_hgr/fig5d_background128_v35/"
        "FIP_Fig5D_background_materials_v35.csv"
    )
    if not old_path.is_file():
        raise FileNotFoundError(f"completed v35 background list is missing: {old_path}")
    old = pd.read_csv(old_path, low_memory=False)
    if "sample_index" not in old:
        raise ValueError("v35 background list lacks sample_index")
    old_indices = pd.to_numeric(old["sample_index"], errors="raise").to_numpy(np.int64)
    if not np.array_equal(old_indices, indices):
        raise ValueError("v37 deterministic background pool differs from completed v35")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection-csv", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--background-n", type=int, default=DEFAULT_BACKGROUND_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--quadrature-points", type=int, default=25)
    parser.add_argument("--record-batch-size", type=int, default=2)
    parser.add_argument("--background-batch-size", type=int, default=8)
    parser.add_argument("--factor-vjp-chunk", type=int, default=3)
    parser.add_argument("--smoke-records", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 25 <= int(args.quadrature_points) <= 50:
        raise ValueError("production IH requires 25-50 quadrature points")
    if min(args.background_n, args.record_batch_size, args.background_batch_size) <= 0:
        raise ValueError("background and batch sizes must be positive")

    root = args.root.resolve()
    out = (args.output_dir or root / "results/fip_hgr/fig5_candidate_gallery_v37").resolve()
    out.mkdir(parents=True, exist_ok=True)
    chunks = out / "chunks_six_background_ih"
    chunks.mkdir(parents=True, exist_ok=True)
    pairs = load_new_pairs(root, args.selection_csv)
    ctx = load_model("fip_hgr", root, root / "results/fip_hgr", smooth_dominance=True)
    frame = load_samples_frame("fip_hgr", root, root / "results/fip_hgr").reset_index(drop=True)
    dimensions = (len(frame), frame["cluster_id"].nunique(), frame["env_index"].nunique())
    if dimensions != (EXPECTED_RECORDS, EXPECTED_MATERIALS, EXPECTED_ENVIRONMENTS):
        raise ValueError(f"locked FIP dimensions changed: {dimensions}")
    if not frame["partition"].astype(str).eq("full_train").all():
        raise ValueError("record IH requires the locked full_train refit")

    factor_names = [str(value) for value in ctx["env_feature_names"]]
    for row in pairs.itertuples(index=False):
        index = int(row.environment_factor_index)
        if factor_names[index] != str(row.environment_factor):
            raise ValueError(
                f"environment factor mismatch: {index} -> {factor_names[index]!r}, "
                f"selection has {row.environment_factor!r}"
            )
    selected_snps = pairs["snp_index"].astype(np.int64).to_numpy()
    unique_factors = np.sort(pairs["environment_factor_index"].astype(np.int64).unique())
    factor_lookup = {int(value): i for i, value in enumerate(unique_factors.tolist())}
    pair_factor_local = np.asarray([
        factor_lookup[int(value)] for value in pairs["environment_factor_index"]
    ], dtype=np.int64)
    pair_snp_local = np.arange(EXPECTED_NEW_PAIRS, dtype=np.int64)

    backgrounds, background_indices, background_frame = load_backgrounds(
        root, ctx, frame, int(args.background_n), int(args.seed),
    )
    verify_v35_background(root, background_indices)
    background_hash = array_sha256(background_indices)
    background_frame.to_csv(out / "FIP_Fig5D_background_materials_v37.csv", index=False)
    checkpoint = Path(ctx["assembly"]["checkpoint"])
    checkpoint_hash = file_sha256(checkpoint)
    env_ref = np.asarray(ctx["assembly"]["env_ref"], dtype=np.float32)
    all_indices = np.arange(len(frame), dtype=np.int64)
    if args.smoke_records:
        all_indices = all_indices[:min(int(args.smoke_records), len(all_indices))]

    chunk_paths: list[Path] = []
    processed = 0
    for batch in iter_sample_batches(
        "fip_hgr", root, all_indices, batch_size=int(args.record_batch_size),
        res_dir=root / "results/fip_hgr", ctx=ctx,
    ):
        indices = np.asarray(batch["sample_idx"], dtype=np.int64)
        chunk_path = chunks / f"records_{int(indices[0]):04d}_{int(indices[-1]) + 1:04d}.npz"
        chunk_paths.append(chunk_path)
        if not args.force and valid_chunk(
            chunk_path, indices, selected_snps, unique_factors, background_hash,
            checkpoint_hash, int(args.quadrature_points),
        ):
            processed += len(indices)
            print(f"six-pair background IH reused: {processed}/{len(all_indices)}", flush=True)
            continue

        record_n = len(indices)
        summed = np.zeros((record_n, EXPECTED_NEW_PAIRS), dtype=np.float64)
        for bg_start in range(0, len(backgrounds), int(args.background_batch_size)):
            background = torch.as_tensor(
                backgrounds[bg_start:bg_start + int(args.background_batch_size)],
                device=ctx["device"],
            )
            background_batch_n = len(background)
            foreground = (
                batch["x_std"][:, None, :]
                .expand(record_n, background_batch_n, -1)
                .reshape(record_n * background_batch_n, -1)
            )
            baseline = (
                background[None, :, :]
                .expand(record_n, background_batch_n, -1)
                .reshape(record_n * background_batch_n, -1)
            )
            environments = (
                batch["env"][:, None, :]
                .expand(record_n, background_batch_n, -1)
                .reshape(record_n * background_batch_n, -1)
            )
            missing = None
            if batch["missing_mask"] is not None:
                missing = (
                    batch["missing_mask"][:, None, :]
                    .expand(record_n, background_batch_n, -1)
                    .reshape(record_n * background_batch_n, -1)
                )
            lattice = integrated_hessians_background(
                ctx["model"], foreground, environments, baseline,
                selected_snps, env_ref, factor_indices=unique_factors,
                n_quad=int(args.quadrature_points), missing_mask=missing,
                factor_vjp_chunk=int(args.factor_vjp_chunk),
            )
            lattice = (
                lattice.detach().cpu().numpy().astype(np.float64)
                .reshape(record_n, background_batch_n, len(selected_snps), len(unique_factors))
            )
            selected = lattice[:, :, pair_snp_local, pair_factor_local]
            summed += selected.sum(axis=1)
            del lattice, selected, foreground, baseline, environments, missing
        averaged = (summed / float(len(backgrounds))).astype(np.float32)
        dosage = recover_dosage(
            batch["x_std"], batch["missing_mask"], selected_snps,
            ctx["snp_mean"], ctx["snp_std"],
        )
        np.savez_compressed(
            chunk_path,
            sample_indices=indices,
            signed_ih_pairs=averaged,
            genotype_012=dosage,
            selected_snp_indices=selected_snps,
            selected_factor_indices=unique_factors,
            background_sample_indices=background_indices,
            background_sha256=np.asarray(background_hash, dtype="U"),
            checkpoint_sha256=np.asarray(checkpoint_hash, dtype="U"),
            quadrature_points=np.asarray(int(args.quadrature_points)),
            revision=np.asarray(REVISION, dtype="U"),
        )
        processed += len(indices)
        print(f"six-pair background IH computed: {processed}/{len(all_indices)}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    seen_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    dosage_parts: list[np.ndarray] = []
    for path in chunk_paths:
        with np.load(path, allow_pickle=False) as saved:
            seen_parts.append(np.asarray(saved["sample_indices"], dtype=np.int64))
            value_parts.append(np.asarray(saved["signed_ih_pairs"], dtype=np.float32))
            dosage_parts.append(np.asarray(saved["genotype_012"], dtype=np.int8))
    seen = np.concatenate(seen_parts)
    if not np.array_equal(seen, all_indices):
        raise RuntimeError("final incremental IH chunk ordering changed")
    values = np.concatenate(value_parts)
    dosages = np.concatenate(dosage_parts)
    if not np.isfinite(values).all():
        raise RuntimeError("non-finite background-averaged IH detected")

    selected_frame = frame.iloc[all_indices].reset_index(drop=True)
    mean_abs, mean_signed = material_balanced_summary(selected_frame, values)
    env_map = pd.read_csv(
        root / "results/fip_hgr/hss_annotation_dependence_v27/environment_value_map_v27.csv",
        low_memory=False,
    )
    env_map["environment_index"] = pd.to_numeric(
        env_map["environment_index"], errors="raise",
    ).astype(int)
    context = pd.DataFrame({
        "sample_index": all_indices,
        "material_id": selected_frame["cluster_id"].astype(str),
        "env_index": selected_frame["env_index"].astype(int),
        "env_label": selected_frame[
            "env_label" if "env_label" in selected_frame else "environment_id"
        ].astype(str),
    })
    parts: list[pd.DataFrame] = []
    for position, pair in pairs.iterrows():
        part = context.copy()
        for column in [
            "panel_order", "snp_index", "snp_alias", "gene_id", "gene_symbol",
            "function", "evidence_level", "evidence_ref", "evidence_summary",
        ]:
            part[column] = pair[column]
        part["environment_factor_index"] = int(pair["environment_factor_index"])
        part["environment_factor"] = str(pair["environment_factor"])
        part["genotype_012"] = dosages[:, position]
        part["signed_ih"] = values[:, position]
        part["background_material_mean_abs_ih"] = float(mean_abs[position])
        part["background_material_mean_signed_ih"] = float(mean_signed[position])
        part["background_n"] = int(args.background_n)
        part["background_seed"] = int(args.seed)
        part["selection_material_mean_abs_ih"] = float(pair["selection_material_mean_abs_ih"])
        part["selection_material_mean_signed_ih"] = float(pair["selection_material_mean_signed_ih"])
        part["selection_bootstrap_frequency"] = float(pair["selection_bootstrap_frequency"])
        part["selection_global_label_permutation_p"] = float(
            pair["selection_global_label_permutation_p"]
        )
        mapping = env_map.loc[
            env_map["environment_factor"].astype(str).eq(str(pair["environment_factor"])),
            [
                "environment_index", "plot_value", "plot_scale",
                "raw_value", "model_scaled_value",
            ],
        ].copy()
        if len(mapping) != EXPECTED_ENVIRONMENTS:
            raise ValueError(f"environment map incomplete for {pair['environment_factor']}")
        part = part.merge(
            mapping, left_on="env_index", right_on="environment_index",
            how="left", validate="many_to_one",
        ).rename(columns={
            "plot_value": "environment_value",
            "plot_scale": "environment_scale",
        }).drop(columns=["environment_index"])
        if part["environment_value"].isna().any():
            raise ValueError(f"model-scale environment map incomplete for {pair['environment_factor']}")
        part["ih_background_policy"] = (
            "mean IH over 128 representative real-genotype backgrounds; env_ref unchanged"
        )
        part["revision"] = REVISION
        part["checkpoint_sha256"] = checkpoint_hash
        part["background_sha256"] = background_hash
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    output_path = out / "FIP_Fig5D_six_additional_GxE_record_values_background128_v37.csv.gz"
    result.to_csv(
        output_path, index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    status = "PASS" if len(all_indices) == EXPECTED_RECORDS else "SMOKE"
    audit = {
        "revision": REVISION,
        "status": status,
        "task": "fip_hgr",
        "operation": "compute only six additional strict-HSS pairs for the candidate gallery",
        "training_performed": False,
        "DML_used": False,
        "HSS_rerun": False,
        "bootstrap_rerun": False,
        "permutation_rerun": False,
        "existing_four_pairs_recomputed": False,
        "background_n": int(args.background_n),
        "background_seed": int(args.seed),
        "background_matches_completed_v35": True,
        "environment_reference": "locked env_ref unchanged",
        "quadrature_points": int(args.quadrature_points),
        "n_records": int(len(all_indices)),
        "n_new_pairs": EXPECTED_NEW_PAIRS,
        "checkpoint_sha256": checkpoint_hash,
        "output": str(output_path),
        "interpretation": "predictive interaction attribution relative to the FIP genotype background; not causal",
    }
    write_json(out / "FIP_Fig5D_six_additional_background_IH_v37_audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
