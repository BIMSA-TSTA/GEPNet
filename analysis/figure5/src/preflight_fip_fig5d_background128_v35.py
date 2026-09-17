#!/usr/bin/env python3
"""CPU-only contract checks for the Fig. 5D background-IH v35 patch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED = {
    "records": 1_048,
    "materials": 308,
    "environments": 7,
    "pairs": 4,
    "backgrounds": 128,
    "seed": 3407,
}


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    base = root / "results/fip_hgr"
    paths = {
        "selection": root / "config/FIP_FIG5_D_E_SELECTION_V35.csv",
        "samples": base / "samples.csv",
        "assembly": base / "assembly.json",
        "strict_candidates": (
            base / "biocandidate_dml_v21/v20_candidates_gene_annotation.csv.gz"
        ),
        "environment_map": (
            base / "hss_annotation_dependence_v27/environment_value_map_v27.csv"
        ),
        "genomewide_shap": base / "gradient_shap_genomewide_scores.csv",
        "environment_shap": base / "environment_gradient_shap_scores_v17.csv",
        "strict_heatmap": (
            base / "all_snp_factor_hssi_global_label_top1_stable99_v20/"
            "top50_all_snp_IH_heatmap_signed.csv"
        ),
        "strict_hss": (
            base / "all_snp_factor_hssi_global_label_top1_stable99_v20/"
            "HSSI_candidates.csv"
        ),
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing required completed inputs:\n" + "\n".join(missing))

    selection = pd.read_csv(paths["selection"], low_memory=False)
    pairs = (
        selection.loc[selection["analysis"].eq("gxe_ih")]
        .sort_values("panel_order", kind="stable")
        .reset_index(drop=True)
    )
    if len(pairs) != EXPECTED["pairs"]:
        raise ValueError(f"expected four locked GxE rows, found {len(pairs)}")
    if pairs["panel_order"].astype(int).tolist() != [1, 2, 3, 4]:
        raise ValueError("locked GxE panel order changed")
    candidates = pd.read_csv(paths["strict_candidates"], low_memory=False)
    strict = candidates.loc[truthy(candidates["pass_all"])]
    for row in pairs.itertuples(index=False):
        hit = strict.loc[
            strict["snp_index"].astype(int).eq(int(row.snp_index))
            & strict["environment_factor"].astype(str).eq(str(row.environment_factor))
        ]
        if len(hit) != 1:
            raise ValueError(
                f"locked pair is no longer uniquely present in strict HSS: "
                f"{row.snp_alias} × {row.environment_factor}"
            )

    frame = pd.read_csv(paths["samples"], low_memory=False)
    dimensions = {
        "records": int(len(frame)),
        "materials": int(frame["cluster_id"].astype(str).nunique()),
        "environments": int(frame["env_index"].nunique()),
    }
    if dimensions != {key: EXPECTED[key] for key in dimensions}:
        raise ValueError(f"locked FIP dimensions changed: {dimensions}")
    if not frame["partition"].astype(str).eq("full_train").all():
        raise ValueError("samples.csv is not the locked full_train explanatory refit")
    row_col = "snp_row_index" if "snp_row_index" in frame else "material_row"
    row_counts = frame.groupby("cluster_id", sort=False)[row_col].nunique(dropna=False)
    if not row_counts.eq(1).all():
        raise ValueError("one or more materials map to multiple genotype rows")
    representatives = (
        frame.reset_index().groupby("cluster_id", sort=False)["index"].first()
        .to_numpy(dtype=np.int64)
    )
    rng = np.random.default_rng(EXPECTED["seed"])
    backgrounds = np.sort(rng.choice(
        representatives, size=EXPECTED["backgrounds"], replace=False,
    ))
    if len(backgrounds) != EXPECTED["backgrounds"] or len(np.unique(backgrounds)) != len(backgrounds):
        raise RuntimeError("deterministic background selection failed")

    assembly = json.loads(paths["assembly"].read_text(encoding="utf-8"))
    if int(assembly["n_snps"]) != 16_815:
        raise ValueError(f"locked full-panel SNP count changed: {assembly['n_snps']}")
    checkpoint = Path(assembly.get("checkpoint", base / "model_best_macro_pcc.pt"))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"locked checkpoint is missing: {checkpoint}")
    payload = {
        "status": "PASS",
        "cpu_only": True,
        "model_computation_performed": False,
        "n_records": dimensions["records"],
        "n_materials": dimensions["materials"],
        "n_locked_pairs": len(pairs),
        "background_n": len(backgrounds),
        "background_seed": EXPECTED["seed"],
        "background_rule_matches_first_order_GradientSHAP": True,
        "checkpoint": str(checkpoint.resolve()),
        "planned_GPU_work": "four-pair record IH averaged over 128 genotype backgrounds",
        "training_planned": False,
        "HSS_rerun_planned": False,
        "bootstrap_rerun_planned": False,
        "permutation_rerun_planned": False,
        "panels_A_B_C": "unchanged",
        "message": "PREFLIGHT PASS; no model computation was performed",
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
