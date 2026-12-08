#!/usr/bin/env python3
"""Summarize held-out GBLUP, reaction norm and genotype-mean results by task."""
from __future__ import annotations

import argparse
import glob
import os
import sys

import pandas as pd

NEED = ["dataset", "scenario", "trait", "method", "task_id", "macro_pcc"]
EXTRA_CANDIDATES = ["pooled_pcc", "atomic_task_pcc_mean",
                    "n_test_env", "n_train", "n_test", "seed", "y_true_std"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="Directory containing task-level metrics.csv files")
    ap.add_argument("--out", default=os.getcwd(),
                    help="output directory (default: current directory)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.results, "**", "metrics.csv"),
                             recursive=True))
    if not files:
        print(f"[FAIL] no metrics.csv under {args.results}", file=sys.stderr)
        print("       check the path, or pass --results", file=sys.stderr)
        return 2
    print(f"[ok] found {len(files)} metrics.csv")

    frames, bad = [], []
    for f in files:
        try:
            frames.append(pd.read_csv(f))
        except Exception as exc:                              # noqa: BLE001
            bad.append((f, str(exc)))
    if bad:
        print(f"[warn] {len(bad)} unreadable file(s), first: {bad[0]}")
    d = pd.concat(frames, ignore_index=True)

    missing = [c for c in NEED if c not in d.columns]
    if missing:
        print(f"[FAIL] metrics.csv lacks required column(s): {missing}",
              file=sys.stderr)
        print(f"       available: {list(d.columns)}", file=sys.stderr)
        return 2

    keep = NEED + [c for c in EXTRA_CANDIDATES if c in d.columns]
    keep = list(dict.fromkeys(keep))
    d = d[keep].copy()
    d["macro_pcc"] = pd.to_numeric(d["macro_pcc"], errors="coerce")
    n_nan = int(d["macro_pcc"].isna().sum())
    d = d[d["macro_pcc"].notna()]

    # de-duplicate: identical task ids must not be counted twice
    dup = d.duplicated(subset=["dataset", "scenario", "trait", "method", "task_id"]).sum()
    d = d.drop_duplicates(subset=["dataset", "scenario", "trait", "method", "task_id"])

    sort_cols = [c for c in ["dataset", "scenario", "trait", "method", "task_id"]
                 if c in d.columns]
    d = d.sort_values(sort_cols).reset_index(drop=True)

    os.makedirs(args.out, exist_ok=True)
    out_csv = os.path.join(args.out, "baseline_task_metrics.csv")
    d.to_csv(out_csv, index=False)

    g = d.groupby(["dataset", "scenario", "trait", "method"])["macro_pcc"]
    S = g.agg(n_tasks="count", mean="mean", sd="std").reset_index()
    S["se"] = S["sd"] / S["n_tasks"].pow(0.5)
    out_sum = os.path.join(args.out, "baseline_task_summary.csv")
    S.to_csv(out_sum, index=False)

    print(f"[ok] {len(d)} task-level rows, {n_nan} NaN macro_pcc dropped, "
          f"{dup} duplicate rows dropped")
    print(f"[ok] datasets : {sorted(d.dataset.unique())}")
    print(f"[ok] scenarios: {sorted(d.scenario.unique())}")
    print(f"[ok] methods  : {sorted(d.method.unique())}")
    print(f"[ok] wrote {out_csv}")
    print(f"[ok] wrote {out_sum}")

    pd.set_option("display.width", 220)
    print("\n=== mean PCC by dataset, scenario and method ===")
    cell = d.groupby(["dataset", "scenario", "method"])["macro_pcc"].mean().unstack()
    print(cell.round(4).to_string())

    print("\n=== tasks per cell (distinct trait x task_id) and rows per method ===")
    for (ds, sc), sub in d.groupby(["dataset", "scenario"]):
        n_task = len(sub[["trait", "task_id"]].drop_duplicates())
        per = sub.groupby("method").size().to_dict()
        print(f"{ds} {sc}: {n_task} distinct tasks; rows per method {per}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
