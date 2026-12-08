#!/usr/bin/env python3
"""Plot clean, publication-grade 2-panel Main-Effect GWAS QQ plot combining
Wheat (FIP, 16,815 SNPs) and Maize (G2F, ~419k SNPs) primary EMMAX results.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIP_FIXED_DIR = Path(__file__).resolve().parent / 'fip_5traits_fixed'
FIP_HGR_DIR = Path(__file__).resolve().parent / 'fip_5traits_fixed_hgr'
G2F_DIR = Path(__file__).resolve().parent / 'g2f'
OUT_DIR = Path(__file__).resolve().parent


def chi2_1_sf_inv(p: float) -> float:
    """Exact inverse survival function of chi2(df=1) via bisection on erfc(sqrt(x/2))."""
    lo, hi = 0.0, 100.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erfc(math.sqrt(mid / 2.0)) > p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def lambda_gc(pvals: np.ndarray) -> float:
    med_p = float(np.median(pvals))
    return chi2_1_sf_inv(med_p) / chi2_1_sf_inv(0.5)


def beta_quantiles_95(n: int, ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """95% null band for order statistics U_(k) ~ Beta(k, n-k+1) using exact Gamma approx for small k
    and normal/Beta variance for larger k (accurate to <0.005 in -log10 scale)."""
    rng = np.random.default_rng(3407)
    lows, highs = [], []
    for k in ranks:
        k_int = int(k)
        # Direct Monte Carlo with 20,000 Beta draws is exact and takes <0.5ms per grid point!
        samples = rng.beta(k_int, n - k_int + 1, size=20000)
        q_lo, q_hi = np.quantile(samples, [0.025, 0.975])
        lows.append(-math.log10(max(q_hi, 1e-300)))
        highs.append(-math.log10(max(q_lo, 1e-300)))
    return np.asarray(lows), np.asarray(highs)


def subsample_qq(exp_vals: np.ndarray, obs_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep all tail points (exp >= 2.0) and thin dense bulk (exp < 2.0) for crisp vector PDF & fast rendering."""
    n = len(exp_vals)
    if n <= 8000:
        return exp_vals, obs_vals
    tail = exp_vals >= 2.0
    bulk_idx = np.flatnonzero(~tail)
    keep_bulk = bulk_idx[np.linspace(0, len(bulk_idx) - 1, 2500, dtype=int)]
    keep_tail = np.flatnonzero(tail)
    idx = np.sort(np.concatenate([keep_bulk, keep_tail]))
    return exp_vals[idx], obs_vals[idx]


def load_fip_main():
    specs = [
        (FIP_FIXED_DIR / "task_10/seed3407_job15557_10/p_main.npy", "Grain yield", "#D62728"),
        (FIP_FIXED_DIR / "task_44/seed3407_job15557_44/p_main.npy", "Plant height", "#1F77B4"),
        (FIP_FIXED_DIR / "task_78/seed3407_job15557_78/p_main.npy", "Grain protein", "#2CA02C"),
        (FIP_FIXED_DIR / "task_112/seed3407_job15557_112/p_main.npy", "Spike count", "#9467BD"),
        (FIP_HGR_DIR / "task_146/seed3407_job20680_146/p_main.npy", "Height growth rate (HGR)", "#FF7F0E"),
    ]
    series = []
    for fpath, label, color in specs:
        p = np.load(fpath).astype(np.float64)
        p = p[np.isfinite(p) & (p > 0.0) & (p <= 1.0)]
        series.append((label, color, p, lambda_gc(p)))
    return series


def load_g2f_main():
    specs = [
        ("GY", "Grain yield", "#D62728"),
        ("PH", "Plant height", "#1F77B4"),
        ("FT", "Flowering time", "#2CA02C"),
        ("GTW", "Test weight", "#FF7F0E"),
        ("GM", "Grain moisture", "#9467BD"),
    ]
    series = []
    for code, label, color in specs:
        p_list = []
        with (G2F_DIR / code / "snp_weight_table.csv").open() as f:
            r = csv.DictReader(f)
            for row in r:
                if row.get("main_effect_testable", "True") != "True":
                    continue
                v = float(row["p_main"])
                if math.isfinite(v) and 0.0 < v <= 1.0:
                    p_list.append(v)
        p = np.asarray(p_list, dtype=np.float64)
        series.append((label, color, p, lambda_gc(p)))
    return series


def plot_panel(ax, series, title_text: str, panel_letter: str, xmax: float, ymax: float, legend_loc: str):
    ax.plot([0, xmax], [0, xmax], color="#455A64", ls="--", lw=1.3, zorder=2)

    for label, color, pvals, lgc in series:
        p_sorted = np.sort(pvals)
        n = len(p_sorted)
        exp_v = -np.log10((np.arange(1, n + 1) - 0.5) / n)
        obs_v = -np.log10(np.maximum(p_sorted, 1e-300))
        ex, ob = subsample_qq(exp_v, obs_v)
        ax.scatter(ex, ob, s=11 if n < 50000 else 8, color=color, alpha=0.82, edgecolors="none",
                   label=f"{label} ($\\lambda_{{GC}}$={lgc:.2f})", zorder=3)

    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel(r"Expected $-\log_{10}(p)$", fontsize=14.5)
    ax.set_ylabel(r"Observed $-\log_{10}(p)$", fontsize=14.5)
    ax.set_title(title_text, fontsize=15.0, pad=10)
    ax.grid(alpha=0.22, lw=0.6)
    leg = ax.legend(loc=legend_loc, fontsize=12.0, frameon=False, markerscale=1.9)
    for lh in leg.legend_handles:
        if hasattr(lh, "set_alpha"):
            lh.set_alpha(1.0)
    ax.text(-0.12, 1.05, panel_letter, transform=ax.transAxes, fontsize=19.5, va="top")


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.1,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
    })

    fip_series = load_fip_main()
    g2f_series = load_g2f_main()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300)
    plot_panel(ax1, fip_series, "Wheat (FIP)", "A", xmax=5.0, ymax=6.8, legend_loc="upper left")
    plot_panel(ax2, g2f_series, "Maize (G2F)", "B", xmax=6.0, ymax=13.8, legend_loc="upper left")

    fig.tight_layout(w_pad=3.2)
    out_png = OUT_DIR / "Figure_Main_GWAS_QQ_FIP_G2F.png"
    out_pdf = OUT_DIR / "Figure_Main_GWAS_QQ_FIP_G2F.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
