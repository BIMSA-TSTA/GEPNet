#!/usr/bin/env python3
"""Rerun the retained linear, quadratic, and null cases at E=10 and E=20."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")

from run_task import run

MANIFEST = Path(__file__).resolve().parents[1] / "results/grid_e10_e20_standard_metrics.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--task-id", help="Run one archived case")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with MANIFEST.open(newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if args.task_id is None or row["task_id"] == args.task_id]
    tasks = [{
        "task_id": row["task_id"], "panel": row["panel"], "model": row["model"],
        "mechanism": row["mechanism"], "n_environments": int(row["n_environments"]),
        "h2": float(row["h2"]), "effect": float(row["effect"]),
        "replicate": int(row["replicate"]), "pair_id": row["pair_id"],
    } for row in rows]
    if not tasks:
        parser.error("No case matches the task ID")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run, task, args.results, False, "cpu") for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            future.result()


if __name__ == "__main__":
    main()
