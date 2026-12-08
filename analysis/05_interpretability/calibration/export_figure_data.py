#!/usr/bin/env python3
"""Unified final-candidate, signed-IH heatmap and Top-N SHAP export for FIP/G2F."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from environment_contract import feature_contract

SPECS = {
    "fip_hgr": {"factors": 53, "prefix": "Fig5C"},
    "g2f_ft": {"factors": 34, "prefix": "FigS5C"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(SPECS), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--original-candidates", type=Path, required=True)
    parser.add_argument("--observed", type=Path, required=True)
    parser.add_argument("--shap", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    spec = SPECS[args.task]
    n_factors = spec["factors"]
    prefix = spec["prefix"]
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    final_path = args.candidates.expanduser().resolve()
    original_path = args.original_candidates.expanduser().resolve()
    observed_path = args.observed.expanduser().resolve()
    shap_path = args.shap.expanduser().resolve()
    for path, label in ((final_path, "final"), (original_path, "original"), (observed_path, "observed"), (shap_path, "SHAP")):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label} input: {path}")

    final = pd.read_csv(final_path, low_memory=False)
    required = {"snp_index", "environment_factor", "maximum_null_pass", "maximum_null_p"}
    if not required.issubset(final.columns):
        raise ValueError(f"Final table lacks {sorted(required - set(final.columns))}")
    final = final.copy()
    final["snp_index"] = pd.to_numeric(final["snp_index"], errors="raise").astype(np.int64)
    final["environment_factor"] = final["environment_factor"].astype(str)
    passing = final["maximum_null_pass"].astype(str).str.lower().isin({"true", "1", "yes"})
    if not passing.all() or final["snp_index"].duplicated().any():
        raise ValueError("Final table has non-passing rows or duplicate SNPs")
    if final.duplicated(["snp_index", "environment_factor"]).any():
        raise ValueError("Final table contains duplicate pairs")

    original = pd.read_csv(original_path, low_memory=False)
    original["snp_index"] = pd.to_numeric(original["snp_index"], errors="raise").astype(np.int64)
    if not set(final["snp_index"].astype(int)).issubset(set(original["snp_index"].astype(int))):
        raise ValueError("A final SNP is absent from original strict HSS-IH")

    contract = feature_contract(args.task)
    factors = list(contract["hss_feature_names"])
    model_factors = list(contract["model_feature_names"])
    if len(factors) != n_factors:
        raise RuntimeError(f"{args.task} contract is not {n_factors} factors")
    lookup = {name: i for i, name in enumerate(factors)}
    if "environment_factor_position" in original:
        expected_position = original["environment_factor"].astype(str).map(lookup)
        observed_position = pd.to_numeric(original["environment_factor_position"], errors="coerce")
        mismatch = expected_position.notna() & observed_position.notna() & expected_position.ne(observed_position)
        if mismatch.any():
            raise ValueError("Original candidate environment positions differ from the unified contract")

    with np.load(observed_path, allow_pickle=False) as saved:
        if not {"mean_abs_ih", "mean_signed_ih"}.issubset(saved.files):
            raise ValueError("Observed NPZ requires mean_abs_ih and mean_signed_ih")
        mean_abs = np.asarray(saved["mean_abs_ih"], dtype=np.float64)
        mean_signed = np.asarray(saved["mean_signed_ih"], dtype=np.float64)
    if mean_abs.ndim != 2 or mean_abs.shape[1] != n_factors or mean_signed.shape != mean_abs.shape:
        raise ValueError(f"IH shapes {mean_abs.shape}/{mean_signed.shape}; expected N x {n_factors}")
    if not np.isfinite(mean_abs).all() or not np.isfinite(mean_signed).all():
        raise ValueError("Observed IH matrix contains NaN/Inf")
    if len(final) and final["snp_index"].max() >= mean_abs.shape[0]:
        raise IndexError("Final SNP index lies outside observed matrix")

    unknown = sorted(set(final["environment_factor"]) - set(factors))
    if unknown:
        raise ValueError(f"Unknown final environment factors: {unknown}")
    final["environment_factor_position"] = final["environment_factor"].map(lookup).astype(np.int64)
    final["environment_factor_index"] = final["environment_factor"].map(model_factors.index).astype(np.int64)
    final["flat_index"] = final["snp_index"] * n_factors + final["environment_factor_position"]
    final["snp_alias"] = final["snp_index"].map(lambda x: f"SNP{int(x) + 1:05d}")
    positions = final[["snp_index", "environment_factor_position"]].to_numpy(dtype=np.int64)
    final["material_mean_abs_ih"] = mean_abs[positions[:, 0], positions[:, 1]]
    final["material_mean_signed_ih"] = mean_signed[positions[:, 0], positions[:, 1]]
    final["conditional_F_BH_used"] = False
    final = final.sort_values("snp_index", kind="stable").reset_index(drop=True)
    table_path = out / f"{args.task}_three_stage_candidates.csv"
    final.to_csv(table_path, index=False)

    n = len(final)
    strength = mean_abs.mean(axis=1)
    heat = final[["snp_index"]].copy()
    heat["mean_abs_ih_across_primary_factors"] = strength[heat["snp_index"].to_numpy(dtype=np.int64)]
    signed_rows = mean_signed[heat["snp_index"].to_numpy(dtype=np.int64)]
    heat = pd.concat([heat, pd.DataFrame(signed_rows, columns=factors)], axis=1)
    if n:
        heat = heat.sort_values(["mean_abs_ih_across_primary_factors", "snp_index"], ascending=[False, True], kind="stable").reset_index(drop=True)
    heat_path = out / f"{prefix}_final_signed_IH.csv"
    heat.to_csv(heat_path, index=False)
    markers = final[["snp_index", "snp_alias", "environment_factor", "maximum_null_p"]].copy()
    markers_path = out / f"{prefix}_final_HSS_markers.csv"
    markers.to_csv(markers_path, index=False)

    shap = pd.read_csv(shap_path, low_memory=False)
    if not {"snp_index", "mean_abs_shap"}.issubset(shap.columns):
        raise ValueError("SHAP table requires snp_index and mean_abs_shap")
    shap = shap.copy()
    shap["snp_index"] = pd.to_numeric(shap["snp_index"], errors="raise").astype(np.int64)
    shap["mean_abs_shap"] = pd.to_numeric(shap["mean_abs_shap"], errors="raise")
    shap = shap.sort_values(["mean_abs_shap", "snp_index"], ascending=[False, True], kind="stable").reset_index(drop=True)
    shap.insert(0, "shap_rank", np.arange(1, len(shap) + 1))
    top = shap.head(n).copy()
    final_snps = set(final["snp_index"].astype(int))
    top["in_three_stage_final"] = top["snp_index"].isin(final_snps)
    shared = sorted(final_snps & set(top["snp_index"].astype(int)))
    top.to_csv(out / "GradientSHAP_topN_overlap.csv", index=False)
    overlap = {
        "comparison": "equal-sized GradientSHAP Top N versus three-stage final SNPs",
        "n": int(n), "shared_snps": int(len(shared)), "shared_snp_indices": shared,
        "percent_of_final": 100.0 * len(shared) / n if n else None,
        "shap_path": str(shap_path), "shap_sha256": sha256(shap_path),
    }
    write_json(out / "GradientSHAP_topN_overlap.json", overlap)
    audit = {
        "status": "PASS", "task": args.task, "candidate_pairs": int(n),
        "candidate_snps": int(final["snp_index"].nunique()) if n else 0,
        "assigned_environment_factors": int(final["environment_factor"].nunique()) if n else 0,
        "heatmap_shape": [int(n), n_factors], "full_observed_matrix_shape": list(mean_abs.shape),
        "heatmap_values": "original observed material-balanced signed IH; not recomputed",
        "heatmap_row_order": f"descending mean absolute IH across all {n_factors} factors",
        "models_retrained": 0, "IH_recomputed": False, "conditional_F_BH_used": False,
        "inputs": {
            "final_candidates": str(final_path), "final_candidates_sha256": sha256(final_path),
            "original_candidates": str(original_path), "original_candidates_sha256": sha256(original_path),
            "observed": str(observed_path), "observed_sha256": sha256(observed_path),
        },
        "outputs": {"heatmap": str(heat_path), "markers": str(markers_path), "candidates": str(table_path)},
        "gradient_shap_overlap": overlap,
    }
    write_json(out / "Figure_export_audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
