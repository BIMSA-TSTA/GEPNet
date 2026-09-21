#!/usr/bin/env python3
"""Create the complete public FIP ablation run manifest."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gepnet.ablation_contract import ABLATIONS
from gepnet.reproduction import all_tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/ablation/run_manifest.csv",
    )
    args = parser.parse_args()

    rows = []
    for component_ablation in ABLATIONS:
        for task in all_tasks():
            rows.append(
                {
                    "run_id": len(rows),
                    "component_ablation": component_ablation,
                    "task_id": task.task_id,
                    "trait": task.trait,
                    "setting": task.scenario,
                    "target_environment": task.target_environment,
                    "fold": task.fold,
                }
            )
    frame = pd.DataFrame(rows)
    expected = len(ABLATIONS) * len(all_tasks())
    if len(frame) != expected:
        raise RuntimeError(f"Unexpected manifest size: {len(frame)} != {expected}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(
        f"ABLATION_MANIFEST={args.output}; TASKS={len(all_tasks())}; "
        f"VARIANTS={len(ABLATIONS)}; RUNS={len(frame)}"
    )


if __name__ == "__main__":
    main()
