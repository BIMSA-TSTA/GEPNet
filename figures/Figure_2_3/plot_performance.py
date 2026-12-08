#!/usr/bin/env python3
"""Plot environment generalization and genotype-and-environment generalization."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = {
    ("FIP", "ENV"): "fig_data_FIP_EnvGen_ENV.csv",
    ("FIP", "G_AND_E"): "fig_data_FIP_GandEGen_G_AND_E.csv",
    ("G2F", "ENV"): "fig_data_G2F_EnvGen_ENV.csv",
    ("G2F", "G_AND_E"): "fig_data_G2F_GandEGen_G_AND_E.csv",
}

R11_SLUG = {"GBLUP": "gblup", "reaction_norm": "reaction_norm", "genotype_mean": "genotype_mean"}

# ---------------------------------------------------------------------------
# style: same Morandi palette as the published figure, three new muted hues
# ---------------------------------------------------------------------------
ORDER = ["lgb", "xgb", "rf", "histgb", "exgep", "geformer",
         "gblup", "reaction_norm", "genotype_mean", "ours"]
LABELS = {"lgb": "LightGBM", "xgb": "XGBoost", "rf": "RF", "histgb": "HistGB",
          "exgep": "EXGEP", "geformer": "GEFormer", "gblup": "GBLUP",
          "reaction_norm": "Reaction norm", "genotype_mean": "Genotype mean",
          "ours": "GEPNet"}
COLORS = {"lgb": "#8DA3B8", "xgb": "#C4A484", "rf": "#9BB08D", "histgb": "#ADADAD",
          "exgep": "#9E92B2", "geformer": "#C3A6A0",
          "gblup": "#5F7A6B", "reaction_norm": "#8C6E8E", "genotype_mean": "#8A7A66",
          "ours": "#B0564A"}
OLD_SLUG = {"LightGBM": "lgb", "XGBoost": "xgb", "RF": "rf", "HistGB": "histgb",
            "EXGEP": "exgep", "GEFormer": "geformer", "Ours": "ours"}

FIP_TRAITS = ["yield", "height", "protein", "spike_count_final", "height_max_growth_rate"]
G2F_TRAITS = ["GY", "PH", "FT", "GTW", "GM"]
FULL = {"yield": "Yield", "height": "Height", "protein": "Protein",
        "spike_count_final": "Spike count", "height_max_growth_rate": "Height max growth rate",
        "GY": "Yield", "PH": "Plant height", "FT": "Flowering time",
        "GTW": "Test weight", "GM": "Grain moisture"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 13.5, "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
    "font.weight": "normal", "axes.titleweight": "normal",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load_baselines(dataset: str, scenario: str, baseline_path: Path) -> pd.DataFrame:
    summary = pd.read_csv(baseline_path)
    rows = summary.loc[(summary.dataset == dataset) & (summary.scenario == scenario)].copy()
    if rows.empty:
        raise ValueError(f"No rows for {dataset} {scenario} in {baseline_path}")
    rows["model_slug"] = rows["method"].map(R11_SLUG)
    if rows["model_slug"].isna().any():
        raise ValueError(f"Unknown baseline method in {baseline_path}")
    rows = rows.rename(columns={"mean": "pcc_mean", "n_tasks": "n_units", "sd": "pcc_sd"})
    return rows[["trait", "model_slug", "pcc_mean", "pcc_sd", "n_units", "se"]]


def load(dataset: str, scenario: str, input_dir: Path, baseline_path: Path) -> pd.DataFrame:
    path = input_dir / DATA[(dataset, scenario)]
    table = pd.read_csv(path).copy()
    table["model_slug"] = table["model"].map(OLD_SLUG)
    if table["model_slug"].isna().any():
        raise ValueError(f"Unknown benchmark method in {path}")
    if "se" not in table.columns:
        sd, n = table["pcc_sd"], table["n_units"]
        table["se"] = np.where((sd > 0) & (n > 0), sd / np.sqrt(n), np.nan)
    table = table[["trait", "model_slug", "pcc_mean", "pcc_sd", "n_units", "se"]]
    return pd.concat([table, load_baselines(dataset, scenario, baseline_path)], ignore_index=True)


def present(data: pd.DataFrame) -> list[str]:
    """Models that actually have values in this dataset/scenario."""
    return [m for m in ORDER
            if np.isfinite(data.loc[data.model_slug.eq(m), "pcc_mean"]).any()]


def draw_pcc_panel(ax, data, trait, label, ylabel=None, order=None):
    step = 0.86 / len(order)
    width = 0.62 * step
    vals, los, his = [], [], []
    for mi, m in enumerate(order):
        q = data[(data.model_slug == m) & (data.trait == trait)]
        if not len(q):
            continue
        v = float(q["pcc_mean"].mean())
        e = float(q["se"].iloc[0]) if "se" in q.columns else np.nan
        if not np.isfinite(e):
            n = q["n_units"].iloc[0]
            sd = q["pcc_sd"].iloc[0]
            e = (float(np.sqrt(sd ** 2 / n))
                 if np.isfinite(sd) and np.isfinite(n) and n > 0 else np.nan)
        offset = (mi - (len(order) - 1) / 2) * step
        ax.bar([offset], [v], width, yerr=[e] if np.isfinite(e) else None,
               capsize=1.2, color=COLORS[m], edgecolor="black", linewidth=0.22,
               label=LABELS[m], error_kw={"elinewidth": 0.5, "capthick": 0.5})
        if np.isfinite(v):
            vals.append(v)
            los.append(v - (e if np.isfinite(e) else 0.0))
            his.append(v + (e if np.isfinite(e) else 0.0))
    if vals:
        lo, hi = min(los), max(his)
        pad = (hi - lo) * 0.22 if hi - lo > 1e-6 else 0.05
        ax.set_ylim(0.0, hi + pad)          # y axis starts at zero
    ax.set_xlim(-0.5, 0.5)
    ax.set_xticks([])
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(axis="y", alpha=0.2, linewidth=0.4)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_title(label, fontsize=14, pad=16)


def draw_relative(ax, data, traits, order):
    trel = [m for m in order if m != "ours"]
    rows = []
    for m in trel:
        o, b = [], []
        for t in traits:
            qo = data[(data.model_slug == "ours") & (data.trait == t)]
            qm = data[(data.model_slug == m) & (data.trait == t)]
            if len(qo) and len(qm):
                o.append(float(qo["pcc_mean"].mean()))
                b.append(float(qm["pcc_mean"].mean()))
        if o:
            mo, mb = float(np.mean(o)), float(np.mean(b))
            rows.append({"model": m, "rel": 100.0 * (mo - mb) / abs(mb), "abs_delta": mo - mb})
    R = pd.DataFrame(rows)
    ax.bar(np.arange(len(R)), R["rel"], color=[COLORS[m] for m in R["model"]],
           edgecolor="black", linewidth=0.22, width=0.62)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(np.arange(len(R)))
    ax.set_xticklabels([LABELS[m] for m in R["model"]], rotation=30, ha="right")
    v = R["rel"].to_numpy(float)
    lo, hi = float(np.min(v)), float(np.max(v))
    pad = (hi - lo) * 0.15 if hi - lo > 1e-9 else 0.5
    ax.set_ylim(0.0 if lo >= 0 else lo - pad, hi + pad * 1.9)
    for i, (val, d) in enumerate(zip(v, R["abs_delta"].to_numpy(float))):
        ax.text(i, val + pad * 0.15, f"\u0394 {d:+.03f}", ha="center", va="bottom",
                fontsize=9.0, color="#222222")
    ax.grid(axis="y", alpha=0.2, linewidth=0.4)
    ax.set_ylabel("Improvement (%)")
    return R


def build(dataset_pair, traits_pair, tag, out_prefix, input_dir, baseline_path, output_dir):
    (ds_a, sc_a), (ds_b, sc_b) = dataset_pair
    (tr_a, tr_b) = traits_pair
    data_a = load(ds_a, sc_a, input_dir, baseline_path)
    data_b = load(ds_b, sc_b, input_dir, baseline_path)
    order_a, order_b = present(data_a), present(data_b)

    fig = plt.figure(figsize=(15.2, 13.6))
    gs = fig.add_gridspec(4, 1, height_ratios=[2.6, 2.6, 2.1, 2.1], hspace=0.70)
    fig.text(0.5, 0.988, tag, ha="center", va="top", fontsize=20)

    row_titles = [f"Wheat (FIP)", f"Maize (G2F)", "Wheat (FIP)", "Maize (G2F)"]

    for row, (data, traits, order, title) in enumerate(
            [(data_a, tr_a, order_a, row_titles[0]),
             (data_b, tr_b, order_b, row_titles[1])]):
        sub = gs[row].subgridspec(1, 5, wspace=0.34)
        ax0 = None
        for c, t in enumerate(traits):
            ax = fig.add_subplot(sub[c])
            if c == 0:
                ax0 = ax
            draw_pcc_panel(ax, data, t, FULL[t], ylabel=("PCC" if c == 0 else None),
                           order=order)
        pos = gs[row].get_position(fig)
        ax0.text(-0.30, 1.08, "AB"[row], transform=ax0.transAxes, fontsize=17,
                 ha="center", va="bottom")
        fig.text(pos.x0 + pos.width / 2, pos.y1 + 0.030, title,
                 ha="center", va="bottom", fontsize=15)

    for row, (data, traits, order, title, letter) in enumerate(
            [(data_a, tr_a, order_a, row_titles[2], "C"),
             (data_b, tr_b, order_b, row_titles[3], "D")], start=2):
        ax = fig.add_subplot(gs[row])
        draw_relative(ax, data, traits, order)
        pos = gs[row].get_position(fig)
        ax.text(-0.05, 1.08, letter, transform=ax.transAxes, fontsize=17,
                ha="center", va="bottom")
        fig.text(pos.x0 + pos.width / 2, pos.y1 + 0.030, title,
                 ha="center", va="bottom", fontsize=15)

    handles, labels = [], []
    for ax in fig.axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l and l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.963), columnspacing=1.6, handlelength=1.4)

    fig.savefig(output_dir / f"{out_prefix}.png", dpi=600, bbox_inches="tight")
    fig.savefig(output_dir / f"{out_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_prefix}  ({len(order_a)}/{len(order_b)} bars per panel)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--baseline-summary", type=Path, default=HERE / "data/baseline_task_summary.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    build((("FIP", "ENV"), ("G2F", "ENV")), (FIP_TRAITS, G2F_TRAITS),
          "EnvGen", "Figure_2", args.input_dir, args.baseline_summary, args.output_dir)
    build((("FIP", "G_AND_E"), ("G2F", "G_AND_E")), (FIP_TRAITS, G2F_TRAITS),
          "G&EGen", "Figure_3", args.input_dir, args.baseline_summary, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
