#!/usr/bin/env python3
"""CPU-only preflight for the G2F FT Fig. 5 v38 attribution gallery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from g2f_fig5_common_v38 import (  # noqa: E402
    ANALYSIS, EXPECTED_ENVIRONMENTS, EXPECTED_FACTORS, EXPECTED_MATERIALS,
    EXPECTED_RECORDS, EXPECTED_SNPS, REVISION, base_dir, hss_dir,
    load_selection, snp_alias, validate_gxe_against_hss,
)


def resolve_sources(root: Path, fixture: Path | None) -> dict[str, Path]:
    if fixture is not None:
        return {
            "assembly": fixture / "assembly.json",
            "samples": fixture / "samples.csv",
            "snp_scores": fixture / "gradient_shap_genomewide_scores.csv",
            "snp_audit": fixture / "gradient_shap_audit.json",
            "env_scores": fixture / "environment_gradient_shap_scores_v23.csv",
            "env_audit": fixture / "environment_gradient_shap_audit_v23.json",
            "hss_candidates": fixture / "HSSI_candidates.csv",
            "hss_audit": fixture / "HSSI_audit.json",
            "heatmap": fixture / "top50_screened_snp_IH_heatmap_signed.csv",
            "raw_env": fixture / "G2F_FT_environment_raw_source_values.csv",
            "model_env": fixture / "G2F_FT_environment_model_values.csv",
        }
    base = base_dir(root)
    branch = hss_dir(root)
    return {
        "assembly": base / "assembly.json",
        "samples": base / "samples.csv",
        "snp_scores": base / "gradient_shap_genomewide_scores.csv",
        "snp_audit": base / "gradient_shap_audit.json",
        "env_scores": base / "environment_gradient_shap_scores_v23.csv",
        "env_audit": base / "environment_gradient_shap_audit_v23.json",
        "hss_candidates": branch / "HSSI_candidates.csv",
        "hss_audit": branch / "HSSI_audit.json",
        "heatmap": branch / "top50_screened_snp_IH_heatmap_signed.csv",
        "raw_env": root / "data/g2f_ft_full/train_master.csv",
        "model_env": Path(json.loads((base / "assembly.json").read_text())["env_features_npz"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fixture-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    fixture = args.fixture_dir.resolve() if args.fixture_dir else None
    paths = resolve_sources(root, fixture)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    selection = load_selection(root)
    checks: dict[str, object] = {}
    errors: list[str] = []
    if missing:
        errors.append(f"missing required files: {missing}")
    else:
        assembly = json.loads(paths["assembly"].read_text(encoding="utf-8"))
        samples = pd.read_csv(paths["samples"], low_memory=False)
        scores = pd.read_csv(paths["snp_scores"], low_memory=False)
        env_scores = pd.read_csv(paths["env_scores"], low_memory=False)
        candidates = pd.read_csv(paths["hss_candidates"], low_memory=False)
        heat = pd.read_csv(paths["heatmap"], low_memory=False)
        audit = json.loads(paths["hss_audit"].read_text(encoding="utf-8"))
        profile = (
            len(samples), samples["cluster_id"].astype(str).nunique(),
            samples["env_index"].nunique(), int(assembly["n_snps"]), len(env_scores),
        )
        expected = (
            EXPECTED_RECORDS, EXPECTED_MATERIALS, EXPECTED_ENVIRONMENTS,
            EXPECTED_SNPS, EXPECTED_FACTORS,
        )
        checks["profile"] = profile
        if profile != expected:
            errors.append(f"profile changed: observed={profile}, expected={expected}")
        if len(scores) != EXPECTED_SNPS:
            errors.append(f"genome-wide SNP score rows changed: {len(scores)}")
        expected_indices = np.arange(EXPECTED_SNPS, dtype=np.int64)
        if not np.array_equal(scores["snp_index"].to_numpy(np.int64), expected_indices):
            errors.append("genome-wide SNP indices are not exactly 0..427477")
        ranked = scores.sort_values("mean_abs_shap", ascending=False, kind="stable").head(10)
        expected_top = selection.loc[selection["analysis"].eq("first_order_shap")]
        for row in expected_top.itertuples(index=False):
            hit = ranked.loc[ranked["snp_index"].astype(int).eq(int(row.snp_index))]
            if len(hit) != 1:
                errors.append(f"configured first-order SNP left Top10: {row.snp_alias}")
            else:
                observed_rank = int(np.flatnonzero(ranked["snp_index"].to_numpy() == row.snp_index)[0]) + 1
                if observed_rank != int(row.shap_rank):
                    errors.append(f"SHAP rank changed for {row.snp_alias}: {observed_rank}")
        if (
            audit.get("status") != "PASS"
            or audit.get("claim_scope")
            != "conditional on the pre-locked genome-wide first-order top-1% SNP screen"
            or int(audit.get("n_candidates", -1)) != 648
            or int(audit.get("permutation_replicates", -1)) != 100
        ):
            errors.append("strict HSSI audit contract changed")
        if len(candidates) != 648:
            errors.append(f"strict-HSS candidate count changed: {len(candidates)}")
        if len(heat) != 50:
            errors.append(f"heatmap row count changed: {len(heat)}")
        try:
            if fixture is None:
                validate_gxe_against_hss(root, selection)
            else:
                # The same validation, using a temporary view of the flat fixture.
                strict = candidates.copy()
                for row in selection.loc[selection["analysis"].eq("gxe_ih")].itertuples(index=False):
                    hit = strict.loc[
                        strict["snp_index"].astype(int).eq(int(row.snp_index))
                        & strict["environment_factor"].astype(str).eq(str(row.environment_factor))
                    ]
                    if len(hit) != 1:
                        raise ValueError(f"missing locked HSS pair {row.snp_alias}")
                    old = hit.iloc[0]
                    if not np.isclose(float(old["material_mean_abs_ih"]), float(row.selection_material_mean_abs_ih), rtol=1e-6):
                        raise ValueError(f"HSS strength changed for {row.snp_alias}")
        except Exception as exc:
            errors.append(str(exc))
        raw = pd.read_csv(paths["raw_env"], low_memory=False)
        if fixture is not None:
            raw_ids = raw["Env"].astype(str)
            raw_factor_columns = set(raw.columns)
        else:
            raw_ids = raw["Env"].astype(str)
            raw_factor_columns = set(raw.columns)
        env_ids = set(samples["env_label"].astype(str))
        if set(raw_ids) != env_ids:
            errors.append("raw environmental table does not cover exactly the 24 model environments")
        selected_factors = set(
            selection.loc[selection["analysis"].eq("gxe_ih"), "environment_factor"].astype(str)
        )
        if not selected_factors.issubset(raw_factor_columns):
            errors.append("selected environmental factor is absent from raw source table")
        for factor in selected_factors:
            if raw.groupby("Env")[factor].nunique(dropna=False).max() != 1:
                errors.append(f"raw factor is not constant within environment: {factor}")
            if raw[factor].isna().any():
                errors.append(f"raw factor contains missing values: {factor}")
        checks.update({
            "strict_hss_pairs": int(len(candidates)),
            "strict_hss_unique_snps": int(candidates["snp_index"].nunique()),
            "selected_gxe_pairs": 10,
            "selected_first_order_snps": 4,
            "selected_raw_factors": sorted(selected_factors),
        })
    if fixture is None and not missing:
        assembly = json.loads(paths["assembly"].read_text(encoding="utf-8"))
        server_only = [
            Path(assembly["checkpoint"]), Path(assembly["full_memmap"]),
            Path(assembly["snp_mean_npy"]), Path(assembly["snp_std_npy"]),
            Path(assembly["snp_median_npy"]), Path(assembly["g_weight_npy"]),
            Path(assembly["gxe_weight_npy"]), Path(assembly["env_features_npz"]),
            root / "vendor/g2f_trainer/train_v15_latest_external_weights.py",
        ]
        absent = [str(path) for path in server_only if not path.is_file()]
        if absent:
            errors.append(f"server-only model inputs missing: {absent}")
    payload = {
        "revision": REVISION,
        "status": "PASS" if not errors else "FAIL",
        "cpu_only": True,
        "model_loaded": False,
        "training_performed": False,
        "HSS_rerun": False,
        "bootstrap_rerun": False,
        "permutation_rerun": False,
        "source_HSS_analysis": ANALYSIS,
        "checks": checks,
        "errors": errors,
        "next_GPU_work": "record-level GradientSHAP for 4 SNPs and background-averaged IH for 10 already-selected strict-HSS pairs",
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
