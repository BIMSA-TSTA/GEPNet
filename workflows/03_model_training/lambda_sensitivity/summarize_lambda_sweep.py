#!/usr/bin/env python3
"""Aggregate FIP and G2F full_weighted Macro-PCC across all completed lambda folders
(plus optional baseline lambda=0.75 CSVs) and report overall, scenario, and trait-level fluctuation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def load_fip(root: Path, base_csv: Path | None) -> pd.DataFrame:
    frames = []
    if base_csv and base_csv.is_file():
        df = pd.read_csv(base_csv)
        df = df[df["condition"] == "full_weighted"].copy()
        df["lam"] = 0.75
        frames.append(df[["lam", "trait", "scenario", "macro_pcc"]])
    fip_dir = root / "fip"
    if fip_dir.is_dir():
        for d in sorted(fip_dir.glob("lam_*")):
            p = d / "results_summary.csv"
            if not p.is_file():
                continue
            lam = float(d.name.removeprefix("lam_").replace("p", "."))
            df = pd.read_csv(p)
            df = df[df["condition"] == "full_weighted"].copy()
            df["lam"] = lam
            frames.append(df[["lam", "trait", "scenario", "macro_pcc"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_g2f(root: Path, base_csv: Path | None) -> pd.DataFrame:
    frames = []
    if base_csv and base_csv.is_file():
        df = pd.read_csv(base_csv)
        df = df[df["condition"] == "full_weighted"].copy()
        df["lam"] = 0.75
        frames.append(df[["lam", "trait", "scheme", "macro_pcc"]].rename(columns={"scheme": "scenario"}))
    g2f_dir = root / "g2f"
    if g2f_dir.is_dir():
        for d in sorted(g2f_dir.glob("lam_*")):
            p = d / "g2f_weighted_lambda_summary.csv"
            if not p.is_file():
                continue
            lam = float(d.name.removeprefix("lam_").replace("p", "."))
            df = pd.read_csv(p)
            df["lam"] = lam
            frames.append(df[["lam", "trait", "scheme", "macro_pcc"]].rename(columns={"scheme": "scenario"}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarize_dataset(name: str, df: pd.DataFrame, out_dir: Path):
    if df.empty:
        print(f"[{name}] No results found yet.")
        return
    df["macro_pcc"] = pd.to_numeric(df["macro_pcc"], errors="coerce")
    overall = (
        df.groupby("lam")
        .agg(
            n_tasks=("macro_pcc", "count"),
            overall_mean=("macro_pcc", "mean"),
        )
        .reset_index()
    )
    by_sc = df.pivot_table(index="lam", columns="scenario", values="macro_pcc", aggfunc="mean").reset_index()
    summary = overall.merge(by_sc, on="lam", how="left").sort_values("lam")
    out_overall = out_dir / f"{name.lower()}_lambda_sweep_overall.csv"
    summary.to_csv(out_overall, index=False)

    by_trait = df.pivot_table(index=["trait", "scenario"], columns="lam", values="macro_pcc", aggfunc="mean").reset_index()
    out_trait = out_dir / f"{name.lower()}_lambda_sweep_by_trait.csv"
    by_trait.to_csv(out_trait, index=False)

    print(f"\n=== {name} full_weighted Macro-PCC across lambda ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    spread = summary["overall_mean"].max() - summary["overall_mean"].min()
    print(f"Spread (max - min) across lambda: {spread:.4f} | Saved: {out_overall}, {out_trait}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, default=Path.home() / "g+e/lambda_sweep_weighted_results")
    ap.add_argument("--fip-base-csv", type=Path, default=Path.home() / "g+e/reviewer10_results_all/results_summary.csv")
    ap.add_argument("--g2f-base-csv", type=Path, default=Path.home() / "g+e/reviewer10_g2f_original_results_all/g2f_original_model_ablation_summary.csv")
    args = ap.parse_args()

    out_dir = args.results_root / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    summarize_dataset("FIP", load_fip(args.results_root, args.fip_base_csv), out_dir)
    summarize_dataset("G2F", load_g2f(args.results_root, args.g2f_base_csv), out_dir)


if __name__ == "__main__":
    main()
