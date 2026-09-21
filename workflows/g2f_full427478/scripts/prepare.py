#!/usr/bin/env python3
"""Create the frozen 55-task full-SNP G2F GEPNet run manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from g2f_common import build_task_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--five-trait-root", type=Path, required=True)
    parser.add_argument("--g2f-full-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    output_root = args.output_root.expanduser().resolve()
    control = output_root / "control"
    control.mkdir(parents=True, exist_ok=True)
    task_map = build_task_map(
        args.five_trait_root.expanduser().resolve(),
        args.g2f_full_root.expanduser().resolve() / "yield_control",
    )
    if len(task_map) != 55:
        raise RuntimeError(f"Expected 55 G2F tasks, found {len(task_map)}")
    task_map.to_csv(control / "g2f_full427478_task_map.csv", index=False)

    manifest = pd.DataFrame(
        {
            "array_index": task_map["global_index"].astype(int),
            "g2f_index": task_map["global_index"].astype(int),
            "variant": "full_snp_gepnet",
            "trait": task_map["trait"].astype(str),
            "scenario": task_map["scenario"].astype(str),
            "seed": 3407,
        }
    )
    manifest.to_csv(control / "gepnet_full427478_run_manifest.csv", index=False)
    report = {
        "status": "PASS",
        "dataset": "G2F",
        "variant": "full_snp_gepnet",
        "n_snps": 427478,
        "seed": 3407,
        "tasks": 55,
        "environment_holdout": 50,
        "joint_holdout": 5,
        "traits": ["GY", "PH", "FT", "GTW", "GM"],
        "loss": "paired PCC/MSE validation search",
    }
    (control / "PREPARE_REPORT.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
