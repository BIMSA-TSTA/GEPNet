#!/usr/bin/env python3
"""Run the mandatory hard-vs-attribution-model endpoint fidelity gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from attribution_common import (  # noqa: E402
    fig5_root, json_safe, results_dir, verify_attribution_surrogate_fidelity,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--task", choices=("fip_hgr",), required=True)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument("--tolerance", type=float, default=1.0e-5)
    args = parser.parse_args()

    root = (args.root or fig5_root()).resolve()
    res = (args.results_dir or results_dir(args.task, root)).resolve()
    audit = verify_attribution_surrogate_fidelity(
        args.task, root, res, n_samples=args.n_samples, tolerance=args.tolerance
    )
    print(json.dumps(json_safe(audit), indent=2, ensure_ascii=False, allow_nan=False))
    print(f"FIDELITY GATE PASSED for {args.task}", flush=True)


if __name__ == "__main__":
    main()
