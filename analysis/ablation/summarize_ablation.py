#!/usr/bin/env python3
"""Collect completed FIP ablation metrics into one tidy CSV file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for metrics_path in sorted(args.results_root.glob("*/formal/task_*/metrics.json")):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        variant = metrics_path.parents[2].name.upper()
        test = payload.get("test_metrics", {})
        validation = payload.get("validation_metrics", {})
        rows.append(
            {
                "component_ablation": variant,
                "task_id": payload.get("task_id"),
                "trait": payload.get("trait"),
                "setting": payload.get("scenario"),
                "target_environment": payload.get("target_environment"),
                "validation_pcc": validation.get("pearson"),
                "validation_rmse": validation.get("rmse"),
                "test_pcc": test.get("pearson"),
                "test_rmse": test.get("rmse"),
                "best_epoch": payload.get("best_epoch"),
                "checkpoint_metric": payload.get("checkpoint_metric"),
                "pcc_loss_weight": payload.get("loss_weights", {}).get("macro_pcc"),
                "mse_loss_weight": payload.get("loss_weights", {}).get("mse"),
                "metrics_file": str(metrics_path),
            }
        )

    if not rows:
        raise FileNotFoundError(f"No completed formal ablation metrics under {args.results_root}")
    frame = pd.DataFrame(rows).sort_values(
        ["component_ablation", "trait", "task_id"], ignore_index=True
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"ABLATION_SUMMARY={args.output}; ROWS={len(frame)}")


if __name__ == "__main__":
    main()
