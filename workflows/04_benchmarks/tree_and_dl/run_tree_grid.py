#!/usr/bin/env python3
"""Three-gear grid search for the four tree baselines on one G2F task.

Why only the tree baselines: EXGEP (PC764 + 5-fold stack), GEFormer
(1024 tokens / lr 1e-4 / wd 5e-4) and V15 are locked by contract.
See config/tree_grid_3levels.json -> "locked".

Selection rule
--------------
The winner is chosen by the **validation MacroPCC** (unweighted mean of per-environment
PCC on the `inner_validation` split). The test / final2022 predictions are written but
never used to pick a gear, so the reported test number stays honest.

Usage
-----
    # dry run: print the 3 gears (or 27 combos) and the exact commands
    python run_tree_grid.py --model lightgbm --task-id 3 --dry-run
    python run_tree_grid.py --model lightgbm --task-id 3 --dry-run --mode full

    # real run (3 gears)
    python run_tree_grid.py --model lightgbm --task-id 3 --control-root <root with manifest>

    # real run, full 3x3x3 grid, capped for a smoke test
    python run_tree_grid.py --model xgboost --task-id 3 --mode full --max-combos 4

Outputs (under <control_root>/grid_search/<model>/<output_key>/seed<seed>/)
    <combo_id>/ ... full per-combo output (predictions, metrics, group metrics)
    grid_search.json  all combos with validation_macro_pcc + winner
    BEST/predictions_test.csv  winner's test predictions
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))

from run_baseline_task import command_for_task, require_file  # noqa: E402
from src.models.tree_grid import (  # noqa: E402
    MODELS, GEARS, combo_id, expand, gear_params, load, best_of,
    macro_pcc_from_group_csv, override_json,
)

GRID_SCRIPT = PKG / "src" / "models" / "exgep_style_grid.py"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="three-gear grid search for the tree baselines")
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--root", type=Path, default=Path("/home/dcyang/g+e"))
    p.add_argument("--control-root", type=Path,
                   default=None,
                   help="directory holding exgep_env_g_and_e_final2022_task_manifest.csv")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--mode", choices=["gears", "full"], default="gears",
                   help="gears = low/mid/high only (3 runs); full = every combination (3^k)")
    p.add_argument("--max-combos", type=int, default=0, help="cap the number of runs (0 = no cap)")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def build_commands(args, task, project: Path, grid_root: Path) -> list[dict]:
    cfg = load()
    plain = gear_params(args.model, "mid", cfg)          # for a stable combo id shape
    if args.mode == "gears":
        combos = [(g, gear_params(args.model, g, cfg)) for g in GEARS]
    else:
        combos = [(None, c) for c in expand(args.model, cfg)]
    if args.max_combos:
        combos = combos[: args.max_combos]

    out = []
    for gear, params in combos:
        cid = f"{gear}__{combo_id(args.model, params)}" if gear else combo_id(args.model, params)
        out_dir = grid_root / cid
        cmd = command_for_task(task, "exgep", project, out_dir, args.seed)
        cmd[2] = str(GRID_SCRIPT)                       # swap in the grid-capable copy
        cmd += ["--single-base-model", args.model,
                "--param-overrides", override_json({args.model: params})]
        out.append({"combo_id": cid, "gear": gear or "grid", "params": params,
                    "output_dir": out_dir, "command": cmd})
    _ = plain
    return out


def main() -> None:
    args = parse_args()
    if args.task_id < 0 or args.task_id > 11:
        raise ValueError("task-id must be 0..11")
    require_file(GRID_SCRIPT)
    root = args.root.resolve()
    project = root / "GE_model_three_model_comparison"
    control_root = (args.control_root.resolve() if args.control_root
                    else project / "outputs/paper109" / f"exgep_three_models_env_g_and_e_final2022_latest_seed{args.seed}")
    manifest_path = control_root / "exgep_env_g_and_e_final2022_task_manifest.csv"
    require_file(manifest_path)
    manifest = pd.read_csv(manifest_path, low_memory=False)
    selected = manifest.loc[pd.to_numeric(manifest["task_id"], errors="raise").eq(args.task_id)]
    if len(selected) != 1:
        raise ValueError(f"expected one manifest row for task {args.task_id}, got {len(selected)}")
    task = selected.iloc[0]

    grid_root = control_root / "grid_search" / args.model / str(task["output_key"]) / f"seed{args.seed}"
    jobs = build_commands(args, task, project, grid_root)

    print("=" * 110)
    print(f"model : {args.model}")
    print(f"task  : {args.task_id} / {task['scenario']} / {task['task_label']}")
    print(f"mode  : {args.mode}   combos: {len(jobs)}")
    print(f"output: {grid_root}")
    print("=" * 110, flush=True)
    if args.dry_run:
        for j in jobs:
            print(f"[{j['combo_id']}]")
            print("  params :", j["params"])
            print("  out    :", j["output_dir"])
            print("  cmd    :", " ".join(shlex.quote(c) for c in j["command"]))
        return

    grid_root.mkdir(parents=True, exist_ok=True)
    records = []
    t0 = time.time()
    for j in jobs:
        out_dir = j["output_dir"]
        done = (out_dir / "metrics.json").is_file() and (out_dir / "validation_group_metrics.csv").is_file()
        if done and not args.overwrite:
            print(f"[REUSE] {j['combo_id']}")
        else:
            if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
                backup = out_dir.with_name(out_dir.name + time.strftime(".partial_%Y%m%d_%H%M%S"))
                out_dir.rename(backup)
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"[RUN ] {j['combo_id']}", flush=True)
            started = time.time()
            subprocess.run(j["command"], check=True)
            print(f"       done in {time.time() - started:.1f}s", flush=True)
        macro = macro_pcc_from_group_csv(out_dir / "validation_group_metrics.csv")
        metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        records.append({
            "combo_id": j["combo_id"],
            "gear": j["gear"],
            "params": j["params"],
            "validation_macro_pcc": macro,
            "validation_pooled_pcc": (metrics.get("validation_metrics") or {}).get("pcc"),
            "test_macro_pcc": (metrics.get("test_group_summary") or {}).get("mean_pcc_across_env"),
            "n_validation_rows": metrics.get("n_val_rows"),
            "output_dir": str(out_dir),
        })
        print(f"       validation MacroPCC = {macro:.4f}", flush=True)

    winner = best_of(records)
    payload = {"model": args.model, "task_id": int(args.task_id),
               "task_label": str(task["task_label"]), "scenario": str(task["scenario"]),
               "selection_metric": "validation MacroPCC (mean per-environment PCC on inner_validation)",
               "mode": args.mode, "seed": args.seed, "elapsed_sec": round(time.time() - t0, 1),
               "n_combos": len(records), "records": records, "winner": winner}
    (grid_root / "grid_search.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    best_dir = grid_root / "BEST"
    best_dir.mkdir(exist_ok=True)
    for name in ("predictions_test.csv", "predictions_validation.csv",
                 "test_group_metrics.csv", "validation_group_metrics.csv", "metrics.json"):
        src = Path(winner["output_dir"]) / name
        if src.is_file():
            shutil.copy2(src, best_dir / name)
    (best_dir / "winner.json").write_text(json.dumps(winner, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print("=" * 110)
    print("WINNER:", winner["combo_id"], "validation MacroPCC =", round(winner["validation_macro_pcc"], 4))
    print("params:", winner["params"])
    print("written:", grid_root / "grid_search.json", "and", best_dir)
    print("=" * 110, flush=True)


if __name__ == "__main__":
    main()
