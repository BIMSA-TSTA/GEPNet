#!/usr/bin/env python3
"""Compare G2F Macro-PCC for GEPNet and GE-BiFormer on matched LD-pruned panels."""

import argparse
import csv
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
KEY = ("run_id", "source_task_id", "trait", "scenario", "target_environment")


def load_runs(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    labels = {tuple(row[name] for name in KEY) for row in rows}
    if len(rows) != len(labels) or any(int(row["n_snps"]) != 16815 for row in rows):
        raise ValueError(f"Duplicate task IDs or unexpected panel size in {path}")
    return {tuple(row[name] for name in KEY): float(row["MacroPCC"]) for row in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gepnet", type=Path, default=HERE / "data/v21_g2f_ld16815_atomic_55.csv")
    parser.add_argument("--gebiformer", type=Path, default=HERE / "data/ge_biformer_g2f_ld16815_atomic_55.csv")
    parser.add_argument("--output", type=Path, default=HERE / "matched_panel_macro_pcc.csv")
    args = parser.parse_args()
    gepnet, gebiformer = load_runs(args.gepnet), load_runs(args.gebiformer)
    if gepnet.keys() != gebiformer.keys() or len(gepnet) != 55:
        raise ValueError("Expected the same 55 held-out evaluations for both methods")
    groups = sorted({(key[2], key[3]) for key in gepnet})
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("trait", "scenario", "n_tasks", "gepnet_mean_macro_pcc",
                         "ge_biformer_mean_macro_pcc", "difference"))
        for trait, scenario in groups:
            task_keys = [key for key in gepnet if key[2:4] == (trait, scenario)]
            first = mean(gepnet[key] for key in task_keys)
            second = mean(gebiformer[key] for key in task_keys)
            writer.writerow((trait, scenario, len(task_keys), first, second, first - second))


if __name__ == "__main__":
    main()
