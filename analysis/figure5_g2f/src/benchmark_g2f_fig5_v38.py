#!/usr/bin/env python3
"""Run an exact small GPU benchmark before submitting the 48-task workflow."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from g2f_fig5_common_v38 import REVISION, base_dir, output_dir, write_json  # noqa: E402


def timed(command: list[str]) -> float:
    start = time.perf_counter()
    subprocess.run(command, check=True)
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--smoke-records", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    smoke = int(args.smoke_records)
    if smoke < 1:
        raise ValueError("smoke-records must be positive")
    out = output_dir(root) / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    common = ["--root", str(root), "--env-index", "0", "--smoke-records", str(smoke), "--force"]
    shap_seconds = timed([
        python, str(HERE / "export_g2f_record_gradientshap_v38.py"),
        *common, "--output-dir", str(out / "gradientshap"),
        "--background-n", "128", "--nsamples", "200", "--batch-size", "2",
    ])
    ih_seconds = timed([
        python, str(HERE / "export_g2f_background_ih_v38.py"),
        *common, "--output-dir", str(out / "ih"),
        "--background-n", "128", "--quadrature-points", "25",
        "--record-batch-size", "1", "--background-batch-size", "4",
    ])
    samples = pd.read_csv(base_dir(root) / "samples.csv", usecols=["env_index"])
    counts = samples.groupby("env_index").size().sort_index()
    if len(counts) != 24:
        raise ValueError("benchmark profile no longer has 24 environments")
    shap_per_record = shap_seconds / smoke
    ih_per_record = ih_seconds / smoke
    shap_gpu_hours = shap_per_record * len(samples) / 3600.0
    ih_gpu_hours = ih_per_record * len(samples) / 3600.0
    max_records = int(counts.max())
    max_shap_job_hours = shap_per_record * max_records / 3600.0
    max_ih_job_hours = ih_per_record * max_records / 3600.0
    payload = {
        "revision": REVISION,
        "status": "PASS",
        "benchmark_contract": {
            "environment_index": 0,
            "records": smoke,
            "background_real_materials": 128,
            "GradientSHAP_nsamples": 200,
            "IH_quadrature_points": 25,
            "selected_first_order_SNPs": 4,
            "selected_strict_HSS_pairs": 10,
        },
        "observed_seconds": {
            "GradientSHAP": shap_seconds,
            "background128_IH": ih_seconds,
        },
        "conservative_linear_estimate": {
            "note": "Includes model startup in per-record timing and therefore tends to overestimate production runtime.",
            "GradientSHAP_total_GPU_hours": shap_gpu_hours,
            "IH_total_GPU_hours": ih_gpu_hours,
            "largest_environment_records": max_records,
            "largest_GradientSHAP_array_task_hours": max_shap_job_hours,
            "largest_IH_array_task_hours": max_ih_job_hours,
            "wall_hours_at_throttle4": (shap_gpu_hours + ih_gpu_hours) / 4.0,
        },
        "formal_submission_safe_under_48h_per_task": bool(
            max(max_shap_job_hours, max_ih_job_hours) < 48.0
        ),
        "training_performed": False,
        "HSS_or_permutation_rerun": False,
    }
    path = output_dir(root) / "G2F_Fig5_v38_GPU_benchmark.json"
    write_json(path, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
