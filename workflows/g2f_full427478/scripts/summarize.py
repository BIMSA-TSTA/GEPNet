#!/usr/bin/env python3
"""Summarize GEPNet GEPNet's own full-SNP G2F test metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from g2f_common import metric_values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    output_root = args.output_root.expanduser().resolve()
    task_map = pd.read_csv(output_root / "control/g2f_full427478_task_map.csv")
    rows: list[dict[str, object]] = []
    missing: list[str] = []

    for task in task_map.itertuples(index=False):
        path = (
            output_root
            / "runs/full_snp_gepnet"
            / str(task.scenario).lower()
            / str(task.trait)
            / f"{int(task.global_index):03d}/predictions_test.csv"
        )
        try:
            frame = pd.read_csv(path, low_memory=False)
            values = metric_values(frame["target"], frame["prediction"])
            rows.append(
                {
                    "task_index": int(task.global_index),
                    "trait": str(task.trait),
                    "scenario": str(task.scenario),
                    **values,
                }
            )
        except Exception as error:
            missing.append(f"{path}: {type(error).__name__}: {error}")

    task_metrics = pd.DataFrame(rows)
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    task_metrics.to_csv(summary_dir / "gepnet_full427478_task_metrics.csv", index=False)
    summaries: list[dict[str, object]] = []
    if not task_metrics.empty:
        for (trait, scenario), group in task_metrics.groupby(["trait", "scenario"]):
            row: dict[str, object] = {
                "trait": trait,
                "scenario": scenario,
                "tasks": len(group),
            }
            for metric in ("pcc", "ccc", "rmse", "mae", "r2"):
                values = pd.to_numeric(group[metric], errors="coerce")
                values = values[np.isfinite(values)]
                row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
                row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            summaries.append(row)
    pd.DataFrame(summaries).to_csv(
        summary_dir / "gepnet_full427478_trait_scenario_metrics.csv", index=False
    )
    complete = sum(
        1
        for path in (output_root / "runs/full_snp_gepnet").rglob("COMPLETE")
        if path.read_text(encoding="utf-8").strip() == "PASS"
    ) if (output_root / "runs/full_snp_gepnet").exists() else 0
    report = {
        "status": "PASS" if complete == 55 and not missing else "INCOMPLETE",
        "variant": "full_snp_gepnet",
        "n_snps": 427478,
        "expected_tasks": 55,
        "complete_tasks": complete,
        "summarized_tasks": len(task_metrics),
        "missing_or_invalid": missing,
        "external_model_comparison": False,
    }
    (summary_dir / "SUMMARY_REPORT.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.require_complete and report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
