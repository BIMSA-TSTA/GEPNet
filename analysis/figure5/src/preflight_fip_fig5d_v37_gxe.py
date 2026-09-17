#!/usr/bin/env python3
"""Validate only the GxE inputs needed for the v37 Figure 5D calculation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


EXPECTED_RECORDS = 1_048
EXPECTED_MATERIALS = 308
EXPECTED_ENVIRONMENTS = 7


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    base = root / "results/fip_hgr"
    paths = {
        "selection": root / "config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv",
        "samples": base / "samples.csv",
        "assembly": base / "assembly.json",
        "candidates": base / "biocandidate_dml_v21/v20_candidates_gene_annotation.csv.gz",
        "environment_map": base / "hss_annotation_dependence_v27/environment_value_map_v27.csv",
        "v35_records": base / "fig5d_background128_v35/FIP_Fig5D_GxE_record_values_background128_v35.csv.gz",
        "v35_backgrounds": base / "fig5d_background128_v35/FIP_Fig5D_background_materials_v35.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing Figure 5D prerequisites:\n" + "\n".join(missing))

    config = pd.read_csv(paths["selection"], low_memory=False, keep_default_na=False)
    gxe = config.loc[config["analysis"].eq("gxe_ih")].copy()
    gxe["panel_order"] = pd.to_numeric(gxe["panel_order"], errors="raise").astype(int)
    if sorted(gxe["panel_order"].tolist()) != list(range(1, 11)):
        raise ValueError("the GxE configuration must contain panel orders 1-10")
    if gxe["compute_group"].value_counts().to_dict() != {"compute_v37": 6, "reuse_v35": 4}:
        raise ValueError("expected four v35 pairs and six incremental v37 pairs")

    candidates = pd.read_csv(paths["candidates"], low_memory=False)
    strict = candidates.loc[truthy(candidates["pass_all"])].copy()
    for row in gxe.itertuples(index=False):
        hit = strict.loc[
            strict["snp_index"].astype(int).eq(int(row.snp_index))
            & strict["environment_factor"].astype(str).eq(str(row.environment_factor))
        ]
        if len(hit) != 1:
            raise ValueError(f"configured pair is not a unique strict-HSS result: {row.snp_alias}")

    samples = pd.read_csv(paths["samples"], low_memory=False)
    dimensions = (
        len(samples), samples["cluster_id"].astype(str).nunique(),
        samples["env_index"].nunique(),
    )
    if dimensions != (EXPECTED_RECORDS, EXPECTED_MATERIALS, EXPECTED_ENVIRONMENTS):
        raise ValueError(f"locked FIP dimensions changed: {dimensions}")

    old = pd.read_csv(paths["v35_records"], low_memory=False)
    old_config = gxe.loc[gxe["compute_group"].eq("reuse_v35")]
    wanted = set(zip(old_config["snp_alias"].astype(str), old_config["environment_factor"].astype(str)))
    found = set(zip(old["snp_alias"].astype(str), old["environment_factor"].astype(str)))
    if found != wanted or not old.groupby(["snp_alias", "environment_factor"]).size().eq(EXPECTED_RECORDS).all():
        raise ValueError("completed v35 record table does not match the four reuse pairs")

    env_map = pd.read_csv(paths["environment_map"], low_memory=False)
    for factor in gxe["environment_factor"].astype(str).unique():
        if len(env_map.loc[env_map["environment_factor"].astype(str).eq(factor)]) != EXPECTED_ENVIRONMENTS:
            raise ValueError(f"environment map is incomplete for {factor}")

    assembly = json.loads(paths["assembly"].read_text(encoding="utf-8"))
    if int(assembly["n_snps"]) != 16_815 or not Path(assembly["checkpoint"]).is_file():
        raise ValueError("locked FIP assembly/checkpoint is unavailable")
    print(json.dumps({
        "status": "PASS", "scope": "Figure 5D GxE only",
        "reused_v35_pairs": 4, "incremental_v37_pairs": 6,
        "unused_first_order_gallery_computation": False,
    }, indent=2))


if __name__ == "__main__":
    main()
