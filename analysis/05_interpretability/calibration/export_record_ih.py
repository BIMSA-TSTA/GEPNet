#!/usr/bin/env python3
"""Unified background-averaged record-level IH export for revised FIP/G2F Fig. D.

Both tasks use the locked task checkpoint, 25 Gauss-Legendre points, unchanged
env_ref and arithmetic averaging over 128 representative real-genotype backgrounds
(seed 3407). FIP additionally proves identity with its original v35 backgrounds.
No training, HSS rerun, bootstrap rerun or conditional F/BH is performed.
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

from attribution_common import (  # noqa: E402
    iter_sample_batches, load_model, load_samples_frame, representative_genotype_indices,
)
from environment_contract import feature_contract  # noqa: E402
from export_fip_background_ih import (  # noqa: E402
    integrated_hessians_background, material_balanced_summary, recover_dosage,
)

SPECS = {
    "fip_hgr": {"factors": 53, "env_ids": 7, "records": 1048, "materials": 308},
    "g2f_ft": {"factors": 34, "env_ids": 24, "records": None, "materials": None},
}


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
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_pairs(task: str, selection: Path, candidates: Path, observed: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    table = pd.read_csv(selection, low_memory=False, keep_default_na=False)
    required = {
        "analysis", "panel_order", "snp_index", "snp_alias", "environment_factor",
        "gene_id", "gene_symbol", "function", "evidence_level", "evidence_ref",
        "evidence_summary", "selection_rule",
    }
    if not required.issubset(table.columns):
        raise ValueError(f"Representative table lacks {sorted(required - set(table.columns))}")
    pairs = table.loc[table["analysis"].eq("gxe_ih")].sort_values("panel_order").reset_index(drop=True)
    if not 1 <= len(pairs) <= 4 or pairs["snp_index"].duplicated().any():
        raise ValueError("Record export requires one to four distinct representative SNPs")
    pairs["snp_index"] = pd.to_numeric(pairs["snp_index"], errors="raise").astype(np.int64)
    for row in pairs.itertuples(index=False):
        if str(row.snp_alias) != f"SNP{int(row.snp_index) + 1:05d}":
            raise ValueError(f"Alias/index mismatch for {row.snp_alias}")

    final = pd.read_csv(candidates, low_memory=False)
    final["snp_index"] = pd.to_numeric(final["snp_index"], errors="raise").astype(np.int64)
    final["environment_factor"] = final["environment_factor"].astype(str)
    with np.load(observed, allow_pickle=False) as saved:
        mean_abs = np.asarray(saved["mean_abs_ih"], dtype=np.float64)
        mean_signed = np.asarray(saved["mean_signed_ih"], dtype=np.float64)
    n_factors = SPECS[task]["factors"]
    if mean_abs.ndim != 2 or mean_abs.shape[1] != n_factors or mean_signed.shape != mean_abs.shape:
        raise ValueError(f"Observed matrix shapes differ from {task} contract")
    contract = feature_contract(task)
    hss = list(contract["hss_feature_names"])
    model = list(contract["model_feature_names"])
    rows = []
    for config in pairs.itertuples(index=False):
        hit = final.loc[final["snp_index"].eq(int(config.snp_index)) & final["environment_factor"].eq(str(config.environment_factor))]
        if len(hit) != 1:
            raise ValueError(f"Representative {config.snp_alias} x {config.environment_factor} is not uniquely in the final set")
        current = hit.iloc[0]
        position = hss.index(str(config.environment_factor))
        rows.append({
            **config._asdict(),
            "environment_factor_position": int(position),
            "environment_factor_index": int(model.index(str(config.environment_factor))),
            "flat_index": int(int(config.snp_index) * n_factors + position),
            "selection_material_mean_abs_ih": float(mean_abs[int(config.snp_index), position]),
            "selection_material_mean_signed_ih": float(mean_signed[int(config.snp_index), position]),
            "selection_maximum_null_p": float(current["maximum_null_p"]),
            "selection_observed_max_normalized_score": float(current["observed_max_normalized_score"]),
            "assigned_pair_was_original": as_bool(current.get("assigned_pair_was_original", False)),
        })
    return pd.DataFrame(rows), mean_abs, mean_signed


def load_backgrounds(task: str, root: Path, ctx: dict[str, Any], frame: pd.DataFrame, n: int, seed: int):
    representatives, _ = representative_genotype_indices(frame)
    if n > len(representatives):
        raise ValueError(f"Requested {n} backgrounds but only {len(representatives)} materials exist")
    rng = np.random.default_rng(int(seed))
    indices = np.sort(rng.choice(representatives, size=int(n), replace=False))
    pieces, observed = [], []
    for batch in iter_sample_batches(
        task, root, indices, batch_size=min(32, len(indices)),
        res_dir=root / "results" / task, ctx=ctx,
    ):
        pieces.append(batch["x_std"].detach().cpu().numpy().astype(np.float32))
        observed.append(np.asarray(batch["sample_idx"], dtype=np.int64))
    if not np.array_equal(np.concatenate(observed), indices):
        raise RuntimeError("Background sample ordering changed")
    background_frame = frame.iloc[indices].copy().reset_index(drop=True)
    background_frame.insert(0, "background_order", np.arange(len(indices), dtype=int))
    background_frame.insert(1, "sample_index", indices)
    return np.concatenate(pieces), indices, background_frame


def valid_chunk(path: Path, indices: np.ndarray, snps: np.ndarray, factors: np.ndarray, n_pairs: int,
                background_hash: str, checkpoint_hash: str, quadrature: int, revision: str) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            return (
                np.array_equal(saved["sample_indices"], indices)
                and saved["signed_ih_pairs"].shape == (len(indices), n_pairs)
                and saved["genotype_012"].shape == (len(indices), n_pairs)
                and np.array_equal(saved["selected_snp_indices"], snps)
                and np.array_equal(saved["selected_factor_indices"], factors)
                and str(saved["background_sha256"].item()) == background_hash
                and str(saved["checkpoint_sha256"].item()) == checkpoint_hash
                and int(saved["quadrature_points"].item()) == int(quadrature)
                and str(saved["revision"].item()) == revision
            )
    except Exception:
        return False


def environment_mapping(task: str, root: Path, ctx: dict[str, Any], pair: Any, raw_path: Path | None) -> pd.DataFrame:
    if task == "fip_hgr":
        env_map = pd.read_csv(
            root / "results/fip_hgr/hss_annotation_dependence_v27/environment_value_map_v27.csv",
            low_memory=False,
        )
        env_map["environment_index"] = pd.to_numeric(env_map["environment_index"], errors="raise").astype(int)
        mapping = env_map.loc[env_map["environment_factor"].astype(str).eq(str(pair.environment_factor))].copy()
        if len(mapping) != 7:
            raise ValueError(f"FIP environment map incomplete for {pair.environment_factor}")
        return mapping[["environment_index", "plot_value", "plot_scale", "raw_value", "model_scaled_value"]]

    path = raw_path or HERE.parent / "inputs/g2f_environment_features_24x34.csv"
    raw = pd.read_csv(path, low_memory=False)
    if raw["environment_id"].astype(str).duplicated().any():
        raise ValueError("G2F raw environment table has duplicate environment_id")
    env_ids = [str(x) for x in ctx["env_ids"]]
    lookup = raw.set_index("environment_id", verify_integrity=True)
    if set(env_ids) != set(lookup.index.astype(str)):
        raise ValueError("G2F raw environment IDs differ from model environment IDs")
    lookup.index = lookup.index.astype(str)
    factor_index = int(pair.environment_factor_index)
    values = lookup.loc[env_ids, str(pair.environment_factor)]
    return pd.DataFrame({
        "environment_index": np.arange(len(env_ids), dtype=np.int64),
        "plot_value": pd.to_numeric(values, errors="coerce").to_numpy(float),
        "plot_scale": "raw",
        "raw_value": pd.to_numeric(values, errors="coerce").to_numpy(float),
        "model_scaled_value": np.asarray(ctx["env_vecs"], dtype=np.float64)[:, factor_index],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(SPECS), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection-csv", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument("--raw-environment", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--background-n", type=int, default=128)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--quadrature-points", type=int, default=25)
    parser.add_argument("--record-batch-size", type=int, default=2)
    parser.add_argument("--background-batch-size", type=int, default=8)
    parser.add_argument("--factor-vjp-chunk", type=int, default=3)
    parser.add_argument("--smoke-records", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 25 <= args.quadrature_points <= 50:
        raise ValueError("Production IH requires 25-50 quadrature points")
    if min(args.background_n, args.record_batch_size, args.background_batch_size) <= 0:
        raise ValueError("Background and batch sizes must be positive")
    root = args.root.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    task = args.task
    revision = f"2026-12-01-{task}-unified-three-stage-background128-v1"
    pairs, _, _ = load_pairs(task, args.selection_csv, args.candidates, args.observed)
    n_pairs = len(pairs)
    chunks = out / f"chunks_{task}_background_ih"
    chunks.mkdir(parents=True, exist_ok=True)

    ctx = load_model(task, root, root / "results" / task, smooth_dominance=True)
    frame = load_samples_frame(task, root, root / "results" / task).reset_index(drop=True)
    if "partition" in frame and not frame["partition"].astype(str).eq("full_train").all():
        raise ValueError("Record IH requires the locked full_train refit")
    spec = SPECS[task]
    dimensions = (len(frame), frame["cluster_id"].nunique(), frame["env_index"].nunique())
    if task == "fip_hgr" and dimensions != (1048, 308, 7):
        raise ValueError(f"Locked FIP dimensions changed: {dimensions}")
    if task == "g2f_ft" and (dimensions[2] != 24 or dimensions[1] < 128):
        raise ValueError(f"G2F dimensions do not satisfy 24 environments and >=128 materials: {dimensions}")

    model_factor_names = [str(x) for x in ctx["env_feature_names"]]
    for row in pairs.itertuples(index=False):
        if model_factor_names[int(row.environment_factor_index)] != str(row.environment_factor):
            raise ValueError(f"Environment index mismatch for {row.snp_alias}")
    selected_snps = pairs["snp_index"].astype(np.int64).to_numpy()
    unique_factors = np.sort(pairs["environment_factor_index"].astype(np.int64).unique())
    factor_lookup = {int(v): i for i, v in enumerate(unique_factors.tolist())}
    pair_factor_local = np.asarray([factor_lookup[int(v)] for v in pairs["environment_factor_index"]], dtype=np.int64)
    pair_snp_local = np.arange(n_pairs, dtype=np.int64)

    backgrounds, background_indices, background_frame = load_backgrounds(
        task, root, ctx, frame, args.background_n, args.seed,
    )
    background_hash = array_sha256(background_indices)
    background_matches_v35 = None
    checkpoint_matches_v35 = None
    if task == "fip_hgr":
        old = pd.read_csv(root / "results/fip_hgr/fig5d_background128_v35/FIP_Fig5D_background_materials_v35.csv")
        old_indices = pd.to_numeric(old["sample_index"], errors="raise").to_numpy(np.int64)
        if not np.array_equal(old_indices, background_indices):
            raise ValueError("Unified FIP backgrounds differ from original v35")
        background_matches_v35 = True
    background_frame.to_csv(out / f"{task}_background_materials_three_stage.csv", index=False)
    checkpoint = Path(ctx["assembly"].get("checkpoint", root / "results" / task / "model_best_macro_pcc.pt"))
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    checkpoint_hash = file_sha256(checkpoint)
    if task == "fip_hgr":
        old_records = pd.read_csv(
            root / "results/fip_hgr/fig5d_background128_v35/FIP_Fig5D_GxE_record_values_background128_v35.csv.gz",
            usecols=["checkpoint_sha256"],
        )
        old_checkpoint_hashes = set(old_records["checkpoint_sha256"].astype(str))
        if old_checkpoint_hashes != {checkpoint_hash}:
            raise ValueError("Unified FIP checkpoint differs from original completed v35")
        checkpoint_matches_v35 = True
    env_ref = np.asarray(ctx["assembly"]["env_ref"], dtype=np.float32)
    all_indices = np.arange(len(frame), dtype=np.int64)
    if args.smoke_records:
        all_indices = all_indices[:min(args.smoke_records, len(all_indices))]

    chunk_paths, processed = [], 0
    for batch in iter_sample_batches(
        task, root, all_indices, batch_size=args.record_batch_size,
        res_dir=root / "results" / task, ctx=ctx,
    ):
        indices = np.asarray(batch["sample_idx"], dtype=np.int64)
        chunk_path = chunks / f"records_{int(indices[0]):05d}_{int(indices[-1]) + 1:05d}.npz"
        chunk_paths.append(chunk_path)
        if not args.force and valid_chunk(chunk_path, indices, selected_snps, unique_factors, n_pairs,
                                          background_hash, checkpoint_hash, args.quadrature_points, revision):
            processed += len(indices)
            print(f"{task} background IH reused: {processed}/{len(all_indices)}", flush=True)
            continue
        record_n = len(indices)
        summed = np.zeros((record_n, n_pairs), dtype=np.float64)
        for start in range(0, len(backgrounds), args.background_batch_size):
            background = torch.as_tensor(backgrounds[start:start + args.background_batch_size], device=ctx["device"])
            background_n = len(background)
            foreground = batch["x_std"][:, None, :].expand(record_n, background_n, -1).reshape(record_n * background_n, -1)
            baseline = background[None, :, :].expand(record_n, background_n, -1).reshape(record_n * background_n, -1)
            environments = batch["env"][:, None, :].expand(record_n, background_n, -1).reshape(record_n * background_n, -1)
            missing = None
            if batch["missing_mask"] is not None:
                missing = batch["missing_mask"][:, None, :].expand(record_n, background_n, -1).reshape(record_n * background_n, -1)
            lattice = integrated_hessians_background(
                ctx["model"], foreground, environments, baseline, selected_snps, env_ref,
                factor_indices=unique_factors, n_quad=args.quadrature_points,
                missing_mask=missing, factor_vjp_chunk=args.factor_vjp_chunk,
            )
            lattice = lattice.detach().cpu().numpy().astype(np.float64).reshape(
                record_n, background_n, len(selected_snps), len(unique_factors),
            )
            selected = lattice[:, :, pair_snp_local, pair_factor_local]
            summed += selected.sum(axis=1)
            del lattice, selected, foreground, baseline, environments, missing
        averaged = (summed / float(len(backgrounds))).astype(np.float32)
        dosage = recover_dosage(batch["x_std"], batch["missing_mask"], selected_snps, ctx["snp_mean"], ctx["snp_std"])
        np.savez_compressed(
            chunk_path, sample_indices=indices, signed_ih_pairs=averaged, genotype_012=dosage,
            selected_snp_indices=selected_snps, selected_factor_indices=unique_factors,
            background_sample_indices=background_indices,
            background_sha256=np.asarray(background_hash, dtype="U"),
            checkpoint_sha256=np.asarray(checkpoint_hash, dtype="U"),
            quadrature_points=np.asarray(args.quadrature_points), revision=np.asarray(revision, dtype="U"),
        )
        processed += len(indices)
        print(f"{task} background IH computed: {processed}/{len(all_indices)}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    seen_parts, value_parts, dosage_parts = [], [], []
    for path in chunk_paths:
        with np.load(path, allow_pickle=False) as saved:
            seen_parts.append(np.asarray(saved["sample_indices"], dtype=np.int64))
            value_parts.append(np.asarray(saved["signed_ih_pairs"], dtype=np.float32))
            dosage_parts.append(np.asarray(saved["genotype_012"], dtype=np.int8))
    if not np.array_equal(np.concatenate(seen_parts), all_indices):
        raise RuntimeError("Final chunk ordering changed")
    values = np.concatenate(value_parts)
    dosages = np.concatenate(dosage_parts)
    if not np.isfinite(values).all():
        raise RuntimeError("Non-finite background-averaged IH")
    selected_frame = frame.iloc[all_indices].reset_index(drop=True)
    mean_abs, mean_signed = material_balanced_summary(selected_frame, values)
    label_column = next((c for c in ("env_label", "environment_id") if c in selected_frame), None)
    if label_column is not None:
        env_labels = selected_frame[label_column].astype(str).to_numpy()
    else:
        env_labels = np.asarray(ctx["env_ids"], dtype=str)[selected_frame["env_index"].astype(int).to_numpy()]
    context = pd.DataFrame({
        "sample_index": all_indices, "material_id": selected_frame["cluster_id"].astype(str),
        "env_index": selected_frame["env_index"].astype(int), "env_label": env_labels,
    })
    parts = []
    for position, pair in pairs.iterrows():
        part = context.copy()
        for column in ("panel_order", "snp_index", "snp_alias", "gene_id", "gene_symbol", "function",
                       "evidence_level", "evidence_ref", "evidence_summary", "selection_rule"):
            part[column] = pair[column]
        part["environment_factor_index"] = int(pair["environment_factor_index"])
        part["environment_factor"] = str(pair["environment_factor"])
        part["flat_index"] = int(pair["flat_index"])
        part["genotype_012"] = dosages[:, position]
        part["signed_ih"] = values[:, position]
        part["background_material_mean_abs_ih"] = float(mean_abs[position])
        part["background_material_mean_signed_ih"] = float(mean_signed[position])
        part["background_n"] = int(args.background_n)
        part["background_seed"] = int(args.seed)
        part["selection_baseline"] = "original strict HSS-IH SNP + new assigned environment + maximum-null p<0.002"
        part["selection_material_mean_abs_ih"] = float(pair["selection_material_mean_abs_ih"])
        part["selection_material_mean_signed_ih"] = float(pair["selection_material_mean_signed_ih"])
        part["selection_bootstrap_frequency"] = np.nan
        part["selection_global_label_permutation_p"] = np.nan
        part["selection_maximum_null_p"] = float(pair["selection_maximum_null_p"])
        part["selection_observed_max_normalized_score"] = float(pair["selection_observed_max_normalized_score"])
        part["assigned_pair_was_original"] = bool(pair["assigned_pair_was_original"])
        mapping = environment_mapping(task, root, ctx, pair, args.raw_environment)
        part = part.merge(mapping, left_on="env_index", right_on="environment_index", how="left", validate="many_to_one")
        part = part.rename(columns={"plot_value": "environment_value", "plot_scale": "environment_scale"}).drop(columns=["environment_index"])
        if part["environment_value"].isna().any():
            raise ValueError(f"Environment values incomplete for {pair.environment_factor}")
        part["ih_background_policy"] = f"mean IH over {args.background_n} representative real-genotype backgrounds; env_ref unchanged"
        part["revision"] = revision
        part["checkpoint_sha256"] = checkpoint_hash
        part["background_sha256"] = background_hash
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    output_path = out / f"{task}_GxE_record_values_background128_three_stage.csv.gz"
    result.to_csv(output_path, index=False, compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    status = "PASS" if not args.smoke_records and args.background_n == 128 else "SMOKE"
    audit = {
        "revision": revision, "status": status, "task": task,
        "operation": "unified three-stage representative record-level IH",
        "training_performed": False, "HSS_rerun": False, "bootstrap_rerun": False,
        "permutation_rerun": False, "conditional_F_BH_used": False,
        "IH_baseline_policy": "arithmetic mean over representative real-genotype backgrounds",
        "background_n": int(args.background_n), "background_seed": int(args.seed),
        "background_matches_completed_v35": background_matches_v35,
        "background_sample_indices_sha256": background_hash,
        "environment_reference": "locked env_ref unchanged", "quadrature_points": int(args.quadrature_points),
        "n_records": int(len(all_indices)), "n_pairs": int(n_pairs),
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_matches_completed_v35": checkpoint_matches_v35,
        "output": str(output_path.resolve()),
        "interpretation": "predictive interaction attribution relative to the genotype background; not causal",
    }
    write_json(out / f"{task}_record_IH_audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
