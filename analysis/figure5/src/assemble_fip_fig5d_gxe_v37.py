#!/usr/bin/env python3
"""Merge the four v35 and six v37 GxE record tables for final Figure 5D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


EXPECTED_RECORDS = 1_048


def validate_source(
    frame: pd.DataFrame, expected: pd.DataFrame, label: str,
) -> pd.DataFrame:
    wanted = set(zip(expected["snp_alias"].astype(str), expected["environment_factor"].astype(str)))
    found = set(zip(frame["snp_alias"].astype(str), frame["environment_factor"].astype(str)))
    if found != wanted:
        raise ValueError(f"{label} pair identities differ from configuration")
    counts = frame.groupby(["snp_alias", "environment_factor"], dropna=False).size()
    if not counts.eq(EXPECTED_RECORDS).all():
        raise ValueError(f"{label} does not contain {EXPECTED_RECORDS} records per pair")
    return frame.copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection-csv", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    base = root / "results/fip_hgr"
    output_dir = base / "fig5_candidate_gallery_v37"
    output_dir.mkdir(parents=True, exist_ok=True)
    selection_path = (
        args.selection_csv or root / "config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv"
    ).resolve()
    config = pd.read_csv(selection_path, low_memory=False, keep_default_na=False)
    selected = config.loc[config["analysis"].eq("gxe_ih")].copy()
    selected["panel_order"] = pd.to_numeric(selected["panel_order"], errors="raise").astype(int)
    selected = selected.sort_values("panel_order", kind="stable")
    if selected["panel_order"].tolist() != list(range(1, 11)):
        raise ValueError("GxE selection must contain panel orders 1-10")

    old_config = selected.loc[selected["compute_group"].eq("reuse_v35")]
    new_config = selected.loc[selected["compute_group"].eq("compute_v37")]
    old = validate_source(pd.read_csv(
        base / "fig5d_background128_v35/FIP_Fig5D_GxE_record_values_background128_v35.csv.gz",
        low_memory=False,
    ), old_config, "v35 source")
    new = validate_source(pd.read_csv(
        output_dir / "FIP_Fig5D_six_additional_GxE_record_values_background128_v37.csv.gz",
        low_memory=False,
    ), new_config, "v37 source")
    records = pd.concat([old, new], ignore_index=True, sort=False)

    for column in ("checkpoint_sha256", "background_sha256"):
        if records[column].astype(str).nunique() != 1:
            raise ValueError(f"{column} differs between v35 and v37 records")
    if set(pd.to_numeric(records["background_n"], errors="raise").astype(int)) != {128}:
        raise ValueError("all Figure 5D records must use background_n=128")

    lookup = selected.set_index("snp_alias", verify_integrity=True)
    metadata = [
        "panel_order", "snp_index", "gene_id", "gene_symbol", "function",
        "evidence_level", "evidence_ref", "evidence_summary", "selection_rule",
    ]
    for column in metadata:
        records[column] = records["snp_alias"].astype(str).map(lookup[column])
    expected_factor = records["snp_alias"].astype(str).map(lookup["environment_factor"])
    if not records["environment_factor"].astype(str).eq(expected_factor.astype(str)).all():
        raise ValueError("an environment factor changed while merging")
    records = records.sort_values(["panel_order", "sample_index"], kind="stable")

    output = output_dir / "FIP_Fig5D_10_GxE_record_values_background128_v37.csv.gz"
    records.to_csv(
        output, index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    audit = {
        "status": "PASS", "scope": "Figure 5D GxE only",
        "pairs": 10, "records_per_pair": EXPECTED_RECORDS,
        "final_plot_candidate_orders": [1, 3, 5, 8],
        "first_order_gallery_assembled": False,
        "output": str(output.resolve()),
    }
    (output_dir / "FIP_Fig5D_GxE_assembly_v37_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
