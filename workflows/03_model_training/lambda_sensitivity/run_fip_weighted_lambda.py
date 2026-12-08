#!/usr/bin/env python3
"""Run FIP full_weighted across all 116 ENV/G_AND_E tasks for a specified lambda value.
Uses the exact existing fip_weighting_filtering_ablation/run_experiment.py with a
temporary JSON config overriding pcc_loss_weight = 2*lambda and mse_loss_weight = 2*(1-lambda).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, required=True, help="Loss balance lambda in (0, 1), e.g. 0.50, 0.60, 0.80, 0.90")
    ap.add_argument("--code-root", type=Path, required=True)
    ap.add_argument("--prior-root", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--train-python", type=Path, default=Path(sys.executable))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    w_pcc = round(2.0 * args.lam, 6)
    w_mse = round(2.0 * (1.0 - args.lam), 6)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = args.work_dir / f"config_lam_{args.lam:.2f}.json"
    cfg = {
        "epochs": 60,
        "patience": 7,
        "batch_size": 32,
        "num_workers": 8,
        "seed": 3407,
        "block_size": 2048,
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "dropout": 0.15,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "pcc_loss_weight": w_pcc,
        "mse_loss_weight": w_mse,
        "checkpoint_metric": "validation_macro_pcc",
        "early_min_delta": 0.0,
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    runner = args.code_root / "fip_weighting_filtering_ablation" / "run_experiment.py"
    if not runner.is_file():
        raise FileNotFoundError(f"Could not find {runner}")

    cmd = [
        str(args.train_python),
        "-u",
        str(runner),
        "--code-root", str(args.code_root),
        "--prior-root", str(args.prior_root),
        "--work-dir", str(args.work_dir),
        "--conditions", "full_weighted",
        "--config", str(cfg_path),
        "--device", "cuda",
        "--train-python", str(args.train_python),
        "--smoke" if args.smoke else "--all",
    ]
    print(f"[FIP] lam={args.lam:.2f} (w_PCC={w_pcc}, w_MSE={w_mse})", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
