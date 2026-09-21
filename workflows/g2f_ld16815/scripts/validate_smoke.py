#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protocol import SELECTED_SNPS, SMOKE_IDS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--smoke-output-root", type=Path, required=True)
    args = parser.parse_args()
    control_root = args.control_root.expanduser().resolve()
    smoke_root = args.smoke_output_root.expanduser().resolve()
    task_map = pd.read_csv(control_root / "control/task_map_55.csv", low_memory=False)
    rows = []
    for run_id in SMOKE_IDS:
        task = task_map.loc[task_map.run_id.eq(run_id)].iloc[0]
        run_dir = smoke_root / "runs" / str(task.output_key) / "seed3407"
        metrics_path = run_dir / "run_metrics.json"
        valid = False
        peak = None
        error = None
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            valid = bool(
                (run_dir / "COMPLETE").is_file()
                and payload.get("status") == "COMPLETE"
                and payload.get("smoke") is True
                and payload.get("model_mode") == "FULL"
                and payload.get("n_snps") == SELECTED_SNPS
                and payload.get("same_panel_as_ge_biformer") is True
            )
            peak = payload.get("cuda_peak_allocated_gb")
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        rows.append(
            {
                "run_id": run_id,
                "trait": str(task.trait),
                "scenario": str(task.scenario),
                "pass": valid,
                "peak_GPU_GiB": peak,
                "error": error,
                "path": str(run_dir),
            }
        )
    passed = sum(row["pass"] for row in rows)
    report = {
        "status": "PASS" if passed == len(SMOKE_IDS) else "FAIL",
        "expected_smoke_tasks": len(SMOKE_IDS),
        "passed_smoke_tasks": passed,
        "model": "GEPNet-FULL-G2F-LD16815",
        "same_panel_as_ge_biformer": True,
        "smoke_run_ids": list(SMOKE_IDS),
        "runs": rows,
    }
    destination = control_root / "control/SMOKE_REPORT.json"
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
