#!/usr/bin/env python3
"""Assign new final environments to prelocked representative SNPs without post-hoc picking."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("fip_hgr", "g2f_ft"), required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    template_path = args.template or HERE.parent / "config" / f"{'FIP' if args.task == 'fip_hgr' else 'G2F'}_representative_SNPs.csv"
    template = pd.read_csv(template_path, low_memory=False, keep_default_na=False)
    final = pd.read_csv(args.candidates, low_memory=False)
    final["snp_index"] = pd.to_numeric(final["snp_index"], errors="raise").astype(int)
    if final["snp_index"].duplicated().any():
        raise ValueError("Final candidates must have one environment per SNP")
    selected = []
    audit_rows = []
    for row in template.sort_values("panel_order").itertuples(index=False):
        hit = final.loc[final["snp_index"].eq(int(row.snp_index))]
        if len(hit) > 1:
            raise ValueError(f"Multiple final rows for representative {row.snp_alias}")
        retained = len(hit) == 1
        audit_rows.append({
            "panel_order": int(row.panel_order), "snp_index": int(row.snp_index),
            "snp_alias": str(row.snp_alias), "gene_symbol": str(row.gene_symbol),
            "retained_in_final": bool(retained),
            "new_environment": str(hit.iloc[0]["environment_factor"]) if retained else None,
            "replacement_selected_by_new_significance": False,
        })
        if retained:
            item = row._asdict()
            item["analysis"] = "gxe_ih"
            item["environment_factor"] = str(hit.iloc[0]["environment_factor"])
            item["maximum_null_p"] = float(hit.iloc[0]["maximum_null_p"])
            item["observed_max_normalized_score"] = float(hit.iloc[0]["observed_max_normalized_score"])
            item["assigned_pair_was_original"] = str(hit.iloc[0].get("assigned_pair_was_original", False))
            selected.append(item)
    if args.task == "fip_hgr":
        if len(final) != 44 or len(selected) != 4:
            raise RuntimeError(
                f"Unified FIP run must reproduce 44 final candidates and all four prelocked representatives; "
                f"found final={len(final)}, representatives={len(selected)}"
            )
    columns = ["analysis"] + [c for c in template.columns] + [
        "environment_factor", "maximum_null_p", "observed_max_normalized_score", "assigned_pair_was_original",
    ]
    selected_frame = pd.DataFrame(selected, columns=columns)
    selected_frame.to_csv(out / "representative_selection.csv", index=False)
    payload = {
        "status": "PASS", "task": args.task,
        "selection_rule": "prelocked representative SNPs only; new final environment; no post-hoc replacement by significance",
        "final_candidates": int(len(final)), "representatives_prelocked": int(len(template)),
        "representatives_retained": int(len(selected)), "record_IH_required": bool(len(selected)),
        "automatic_replacements": 0, "representatives": audit_rows,
    }
    (out / "representative_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
