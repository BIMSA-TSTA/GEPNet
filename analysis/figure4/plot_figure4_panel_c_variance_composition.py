#!/usr/bin/env python3
"""Plot the FIP-only Figure 4 variance-composition panel."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


FULL = {
    "yield": "Yield",
    "height": "Height",
    "protein": "Protein",
    "spike_count_final": "Spike count",
    "height_max_growth_rate": "Height max growth rate",
}
ORDER = ["G_prop", "E_prop", "GxE_prop", "e_prop"]
COLORS = {
    "G_prop": "#4C72B0",
    "E_prop": "#DD8452",
    "GxE_prop": "#55A868",
    "e_prop": "#C8C8C8",
}
LEGEND = {
    "G_prop": "Genetic",
    "E_prop": "Environment",
    "GxE_prop": "G×E",
    "e_prop": "Error",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variance-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.variance_csv)
    if "dataset" in frame.columns:
        frame = frame.loc[frame["dataset"].eq("Wheat")]
    frame = frame.loc[frame["trait"].isin(FULL)].sort_values("G_prop").reset_index(drop=True)
    if len(frame) != 5:
        raise ValueError(f"Expected five FIP traits, found {len(frame)}")

    values = frame[ORDER].to_numpy(dtype=float)
    values = values / values.sum(axis=1, keepdims=True)
    x = np.arange(len(frame))
    bottom = np.zeros(len(frame))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 16,
        "axes.labelsize": 19,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
    })
    fig, ax = plt.subplots(figsize=(8.2, 5.05), constrained_layout=True)
    for column_index, key in enumerate(ORDER):
        ax.bar(
            x,
            values[:, column_index],
            bottom=bottom,
            width=0.62,
            color=COLORS[key],
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += values[:, column_index]

    ax.set_xticks(x)
    ax.set_xticklabels([FULL[name] for name in frame["trait"]], rotation=28, ha="right")
    ax.set_ylabel("Variance proportion")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.2, linewidth=0.4)
    handles = [Patch(facecolor=COLORS[key], label=LEGEND[key]) for key in ORDER]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.08))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(
            args.output_dir / f"figure4_variance_composition_fip.{extension}",
            dpi=600 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()

