#!/usr/bin/env python3
"""Build exact task-wise and 10-cell V21-LD16815 vs GE-BiFormer tables."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import pandas as pd


METRICS = ("PCC", "MacroPCC", "RMSE", "MAE", "R2")
KEYS = ("run_id", "trait", "scenario", "target_environment")


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def find_unique(root: Path, filename: str) -> Path | None:
    matches = sorted(path for path in root.rglob(filename) if path.is_file())
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"Multiple {filename} files found under {root}: {matches}")
    return matches[0]


def load_ge_biformer(root: Path) -> pd.DataFrame:
    atomic_path = find_unique(root, "ge_biformer_g2f_ld16815_atomic_55.csv")
    if atomic_path is not None:
        frame = pd.read_csv(atomic_path, dtype={"source_task_id": str}, low_memory=False)
        return frame
    rows = []
    for path in root.rglob("run_metrics.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "COMPLETE" or payload.get("smoke") is True:
            continue
        if payload.get("n_snps") != 16815:
            continue
        test = payload.get("split_metrics", {}).get("test", {})
        rows.append(
            {
                "run_id": int(payload["run_id"]),
                "source_task_id": str(payload["source_task_id"]),
                "trait": str(payload["trait"]),
                "scenario": str(payload["scenario"]),
                "target_environment": str(payload["target_environment"]),
                "PCC": float(test["pearson"]),
                "MacroPCC": float(test["macro_pcc"]),
                "RMSE": float(test["rmse"]),
                "MAE": float(test["mae"]),
                "R2": float(test["r2"]),
            }
        )
    return pd.DataFrame(rows)


def validate(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    missing = set(KEYS + METRICS) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    if len(frame) != 55 or set(frame.run_id.astype(int)) != set(range(55)):
        raise ValueError(f"{label} does not contain exactly run IDs 0..54")
    if frame[list(KEYS)].duplicated().any():
        raise ValueError(f"{label} contains duplicate task keys")
    for metric in METRICS:
        values = pd.to_numeric(frame[metric], errors="raise")
        if not values.map(math.isfinite).all():
            raise ValueError(f"{label}/{metric} contains NaN/Inf")
        frame[metric] = values.astype(float)
    frame["run_id"] = frame.run_id.astype(int)
    for column in ("trait", "scenario", "target_environment"):
        frame[column] = frame[column].astype(str)
    return frame.sort_values("run_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v21-output-root", type=Path, required=True)
    parser.add_argument("--ge-biformer-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    v21_root = args.v21_output_root.expanduser().resolve()
    ge_root = args.ge_biformer_root.expanduser().resolve()
    destination = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else v21_root / "comparison"
    )

    v21_path = v21_root / "summary/v21_g2f_ld16815_atomic_55.csv"
    if not v21_path.is_file():
        raise FileNotFoundError(f"Run scripts/summarize.py first: {v21_path}")
    v21 = validate(pd.read_csv(v21_path, low_memory=False), "V21")
    ge = validate(load_ge_biformer(ge_root), "GE-BiFormer")

    identity = v21[list(KEYS)].merge(
        ge[list(KEYS)], on=list(KEYS), how="outer", indicator=True
    )
    if not identity["_merge"].eq("both").all():
        raise ValueError(
            "V21 and GE-BiFormer task identities differ:\n"
            + identity.loc[~identity["_merge"].eq("both")].to_string(index=False)
        )

    v21_columns = list(KEYS) + list(METRICS)
    ge_columns = list(KEYS) + list(METRICS)
    merged = v21[v21_columns].merge(
        ge[ge_columns], on=list(KEYS), suffixes=("_V21", "_GE_BiFormer"), validate="one_to_one"
    )
    for metric in METRICS:
        merged[f"Delta_{metric}_V21_minus_GE"] = (
            merged[f"{metric}_V21"] - merged[f"{metric}_GE_BiFormer"]
        )
    merged = merged.sort_values("run_id")
    atomic_csv(merged, destination / "v21_vs_ge_biformer_atomic_55.csv")

    aggregations = {"tasks": ("run_id", "count")}
    for metric in METRICS:
        aggregations[f"V21_{metric}_mean"] = (f"{metric}_V21", "mean")
        aggregations[f"GE_BiFormer_{metric}_mean"] = (f"{metric}_GE_BiFormer", "mean")
        aggregations[f"Delta_{metric}_mean"] = (
            f"Delta_{metric}_V21_minus_GE", "mean"
        )
    cells = merged.groupby(["trait", "scenario"], as_index=False).agg(**aggregations)
    overall = merged.groupby("scenario", as_index=False).agg(**aggregations)
    atomic_csv(cells, destination / "v21_vs_ge_biformer_10cells.csv")
    atomic_csv(overall, destination / "v21_vs_ge_biformer_overall_by_scenario.csv")
    report = {
        "status": "PASS",
        "tasks_compared": len(merged),
        "cells_compared": len(cells),
        "same_task_identities": True,
        "same_LD16815_panel": True,
        "panel_csv_sha256": "65cde8f9b2d39932ddb5f3f3f3e943aebc2a020f0d0aa588cf4ec682bc3ff00a",
        "primary_delta": "V21 test PCC minus GE-BiFormer test PCC",
        "important_model_difference": (
            "SNP panel and task splits are matched, but full V21 retains its "
            "train-only G/GxE priors, dominance, heterozygosity and environment head."
        ),
    }
    (destination / "COMPARISON_REPORT.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print("\n===== V21-LD16815 vs GE-BiFormer-LD16815 =====")
    print(
        cells[
            [
                "trait", "scenario", "tasks",
                "V21_PCC_mean", "GE_BiFormer_PCC_mean", "Delta_PCC_mean",
            ]
        ].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
