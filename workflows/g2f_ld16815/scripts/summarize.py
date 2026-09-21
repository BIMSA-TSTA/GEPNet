#!/usr/bin/env python3
"""Summarize 55 full-GEPNet LD16815 tasks and audit missing/non-finite results."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protocol import TASKS


METRICS = ("pearson", "macro_pcc", "rmse", "mae", "r2")


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def population_sd(values: pd.Series) -> float:
    """Return finite population SD; a one-task joint_holdout cell therefore has SD=0."""
    return float(np.std(values.to_numpy(dtype=float), ddof=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    output_root = args.output_root.expanduser().resolve()
    task_map = pd.read_csv(
        output_root / "control/task_map_55.csv",
        dtype={"source_task_id": str},
        low_memory=False,
    )
    rows, missing, invalid = [], [], []
    for task in task_map.itertuples(index=False):
        run_dir = output_root / "runs" / str(task.output_key) / "seed3407"
        metrics_path = run_dir / "run_metrics.json"
        if not metrics_path.is_file():
            missing.append({"run_id": int(task.run_id), "expected_path": str(metrics_path)})
            continue
        reasons = []
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            test = payload.get("split_metrics", {}).get("test", {})
            if not (run_dir / "COMPLETE").is_file():
                reasons.append("COMPLETE_missing")
            if payload.get("status") != "COMPLETE":
                reasons.append("status_not_COMPLETE")
            if payload.get("n_snps") != 16815:
                reasons.append("n_snps_not_16815")
            if payload.get("same_panel_as_ge_biformer") is not True:
                reasons.append("same_panel_contract_failed")
            if payload.get("model_mode") != "FULL":
                reasons.append("model_not_FULL")
            if payload.get("seed") != 3407:
                reasons.append("seed_mismatch")
            if any(key not in test for key in METRICS):
                reasons.append("test_metrics_missing")
            elif not all(math.isfinite(float(test[key])) for key in METRICS):
                reasons.append("test_metrics_nonfinite")
            for filename in ("predictions_validation.csv", "predictions_test.csv"):
                path = run_dir / filename
                if not path.is_file():
                    reasons.append(f"{filename}_missing")
                else:
                    frame = pd.read_csv(path, low_memory=False)
                    numeric = frame.select_dtypes(include=[np.number]).to_numpy(float)
                    if not np.isfinite(numeric).all():
                        reasons.append(f"{filename}_nonfinite")
            if reasons:
                invalid.append(
                    {"run_id": int(task.run_id), "path": str(metrics_path), "reasons": ";".join(reasons)}
                )
                continue
            rows.append(
                {
                    "run_id": int(task.run_id),
                    "source_task_id": str(task.source_task_id),
                    "trait": str(task.trait),
                    "scenario": str(task.scenario),
                    "target_environment": str(task.target_environment),
                    "PCC": float(test["pearson"]),
                    "MacroPCC": float(test["macro_pcc"]),
                    "RMSE": float(test["rmse"]),
                    "MAE": float(test["mae"]),
                    "R2": float(test["r2"]),
                    "best_epoch": int(payload["best_epoch"]),
                    "best_validation_macro_pcc": float(
                        payload["best_validation_macro_pcc"]
                    ),
                    "elapsed_seconds": float(payload["elapsed_seconds"]),
                    "n_snps": int(payload["n_snps"]),
                    "batch_size": int(payload["batch_size"]),
                }
            )
        except Exception as error:
            invalid.append(
                {
                    "run_id": int(task.run_id),
                    "path": str(metrics_path),
                    "reasons": f"{type(error).__name__}: {error}",
                }
            )

    atomic_columns = (
        "run_id", "source_task_id", "trait", "scenario", "target_environment",
        "PCC", "MacroPCC", "RMSE", "MAE", "R2", "best_epoch",
        "best_validation_macro_pcc", "elapsed_seconds", "n_snps", "batch_size",
    )
    atomic = pd.DataFrame(rows, columns=atomic_columns).sort_values("run_id")
    summary_root = output_root / "summary"
    atomic_csv(atomic, summary_root / "gepnet_g2f_ld16815_atomic_55.csv")
    atomic_csv(
        pd.DataFrame(missing, columns=("run_id", "expected_path")),
        summary_root / "missing_runs.csv",
    )
    atomic_csv(
        pd.DataFrame(invalid, columns=("run_id", "path", "reasons")),
        summary_root / "invalid_runs.csv",
    )
    if len(atomic):
        cells = atomic.groupby(["trait", "scenario"], as_index=False).agg(
            tasks=("run_id", "count"),
            PCC_mean=("PCC", "mean"),
            PCC_sd=("PCC", population_sd),
            MacroPCC_mean=("MacroPCC", "mean"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_sd=("RMSE", population_sd),
            MAE_mean=("MAE", "mean"),
            R2_mean=("R2", "mean"),
            total_hours=("elapsed_seconds", lambda values: float(values.sum() / 3600)),
        )
        overall = atomic.groupby("scenario", as_index=False).agg(
            tasks=("run_id", "count"),
            PCC_mean=("PCC", "mean"),
            PCC_sd=("PCC", population_sd),
            RMSE_mean=("RMSE", "mean"),
            MAE_mean=("MAE", "mean"),
            R2_mean=("R2", "mean"),
            total_hours=("elapsed_seconds", lambda values: float(values.sum() / 3600)),
        )
    else:
        cells, overall = pd.DataFrame(), pd.DataFrame()
    atomic_csv(cells, summary_root / "gepnet_g2f_ld16815_10cells.csv")
    atomic_csv(overall, summary_root / "gepnet_g2f_ld16815_overall_by_scenario.csv")
    tables_finite = all(
        np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy(float)).all()
        for frame in (atomic, cells, overall)
    )
    complete = (
        len(atomic) == TASKS
        and not missing
        and not invalid
        and len(cells) == 10
        and tables_finite
    )
    report = {
        "status": "PASS" if complete else "PARTIAL_PASS" if len(atomic) else "FAIL",
        "expected_tasks": TASKS,
        "completed_tasks": len(atomic),
        "missing_tasks": len(missing),
        "invalid_tasks": len(invalid),
        "expected_cells": 10,
        "completed_cells": len(cells),
        "all_metrics_finite": bool(tables_finite and not invalid),
        "same_panel_as_ge_biformer": True,
        "selected_snps": 16815,
        "seed": 3407,
    }
    (summary_root / "SUMMARY_REPORT.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if invalid or (not complete and not args.allow_partial):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
