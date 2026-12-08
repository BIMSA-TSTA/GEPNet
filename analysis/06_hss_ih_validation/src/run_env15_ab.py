#!/usr/bin/env python3
"""Run 15-environment three-stage HSS-IH simulation for Panels A & B
(linear 180, quadratic 180, null 150, correlated_paired 720 = 1,230 runs)
using 100% identical design, screening, and maximum-null gate functions.
"""
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import concurrent.futures
import csv
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from design import (
    screening_settings,
    second_stage_settings,
    simulate as simulate_std,
    task_seed,
)
from ridge_ih import run_ridge_hss
from two_stage import assign_and_gate
from run_correlated_paired_three_stage import (
    seed_for as seed_for_corr,
    simulate as simulate_corr,
    pair_set,
)

def run_single(task: dict) -> dict:
    mech = task["mechanism"]
    if mech == "correlated_paired":
        data = simulate_corr(task)
        b_seed = seed_for_corr(task, 1)
        p_seed = seed_for_corr(task, 2)
    else:
        data = simulate_std(task, smoke=False)
        b_seed = task_seed(task, 1)
        p_seed = task_seed(task, 2)

    genotype, environment, phenotype = data["genotype"], data["environment"], data["phenotype"]
    settings = screening_settings(False)
    settings.update(bootstrap_seed=b_seed, permutation_seed=p_seed)
    result = run_ridge_hss(
        genotype, environment, phenotype,
        np.zeros(genotype.shape[1]), environment.mean(axis=0), **settings,
    )
    gate_settings = second_stage_settings(False)
    selected_array, _, _, _ = assign_and_gate(
        genotype, environment, phenotype, result["selected_pairs"],
        p_seed, **gate_settings,
    )

    sel = pair_set(selected_array)
    n_sel = len(sel)
    if mech == "null":
        return {
            "mechanism": mech,
            "n_environments": 15,
            "h2": task["h2"],
            "effect": 0.0,
            "rho": "",
            "replicate": task["replicate"],
            "n_selected": n_sel,
            "power": "",
            "macro_fdr": "",
            "decoy_rate": "",
            "null_any_selection": 1.0 if n_sel > 0 else 0.0,
        }

    true_set = pair_set(data["true_pairs"])
    tp = len(sel & true_set)
    power = tp / len(true_set) if true_set else 0.0
    fdr = (n_sel - tp) / n_sel if n_sel > 0 else 0.0
    decoy_rate = ""
    if mech == "correlated_paired":
        decoy_set = pair_set(data["decoy_pairs"])
        decoy_rate = len(sel & decoy_set) / len(decoy_set) if decoy_set else 0.0

    return {
        "mechanism": mech,
        "n_environments": 15,
        "h2": task["h2"],
        "effect": task["effect"],
        "rho": task.get("rho", ""),
        "replicate": task["replicate"],
        "n_selected": n_sel,
        "power": power,
        "macro_fdr": fdr,
        "decoy_rate": decoy_rate,
        "null_any_selection": "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    tasks = []
    for mech in ("linear", "quadratic"):
        for h2, eff in product((0.30, 0.50, 0.70), (0.10, 0.30, 0.50)):
            for rep in range(20):
                tasks.append({"mechanism": mech, "n_environments": 15, "h2": h2, "effect": eff, "replicate": rep})
    for h2 in (0.30, 0.50, 0.70):
        for rep in range(50):
            tasks.append({"mechanism": "null", "n_environments": 15, "h2": h2, "effect": 0.0, "replicate": rep})
    for rho in (0.0, 0.30, 0.70, 0.90):
        for h2, eff in product((0.30, 0.50, 0.70), (0.10, 0.30, 0.50)):
            for rep in range(20):
                tasks.append({
                    "mechanism": "correlated_paired", "n_environments": 15,
                    "h2": h2, "effect": eff, "rho": rho, "replicate": rep,
                })

    print(f"Launching {len(tasks)} runs (E=15) across {args.workers} workers...", flush=True)
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, row in enumerate(ex.map(run_single, tasks, chunksize=4), 1):
            rows.append(row)
            if i % 200 == 0 or i == len(tasks):
                print(f"  Completed {i}/{len(tasks)} ({time.monotonic() - t0:.1f}s)", flush=True)

    fields = ["mechanism", "n_environments", "h2", "effect", "rho", "replicate",
              "n_selected", "power", "macro_fdr", "decoy_rate", "null_any_selection"]
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {args.output} ({len(rows)} rows) in {time.monotonic() - t0:.1f}s")

    # Quick summary
    for mech in ("linear", "quadratic"):
        sub = [r for r in rows if r["mechanism"] == mech]
        print(f"E=15 {mech:10s}: Power={np.mean([r['power'] for r in sub])*100:.1f}%, "
              f"FDR={np.mean([r['macro_fdr'] for r in sub])*100:.1f}%")
    sub_n = [r for r in rows if r["mechanism"] == "null"]
    print(f"E=15 null      : FPR={np.mean([r['null_any_selection'] for r in sub_n])*100:.2f}%")
    for rho in (0.0, 0.30, 0.70, 0.90):
        sub = [r for r in rows if r["mechanism"] == "correlated_paired" and round(float(r["rho"]), 1) == round(rho, 1)]
        print(f"E=15 rho={rho:.1f}   : Power={np.mean([r['power'] for r in sub])*100:.1f}%, "
              f"FDR={np.mean([r['macro_fdr'] for r in sub])*100:.1f}%, "
              f"Decoy={np.mean([r['decoy_rate'] for r in sub])*100:.2f}%")


if __name__ == "__main__":
    main()
