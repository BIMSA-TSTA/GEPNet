#!/usr/bin/env python3
"""Plot trait variance components against held-out GEPNet prediction accuracy."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


HERE = Path(__file__).resolve().parent
FACTORS = {
    "H2_entry": "H$^2$ (entry)",
    "E_prop": "Environment variance share",
    "GxE_prop": "G$\\times$E variance share",
    "e_prop": "Error variance share",
}
CROPS = {"Wheat": ("Wheat (FIP)", "#C49A3C"), "Maize": ("Maize (G2F)", "#228B22")}
SCENARIOS = {"ENV": ("EnvGen", "o"), "G_AND_E": ("G&EGen", "^")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variance", type=Path, default=HERE / "data/variance_components_wheat5_maize5.csv")
    parser.add_argument("--performance", type=Path, default=HERE.parent / "Figure_2_3/data/benchmark_comparison.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    variance = pd.read_csv(args.variance, usecols=["dataset", "trait", *FACTORS])
    scores = pd.read_csv(args.performance, usecols=["dataset", "scenario", "trait", "gepnet"])
    scores["dataset"] = scores["dataset"].map({"FIP": "Wheat", "G2F": "Maize"})
    points = scores.merge(variance, on=["dataset", "trait"], how="left", validate="many_to_one")
    if len(points) != 20 or points[["gepnet", *FACTORS]].isna().any().any():
        raise ValueError("Expected 20 matched crop–trait–scenario points with finite values")

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.9))
    for axis, (field, label) in zip(axes.flat, FACTORS.items()):
        for crop, (_, color) in CROPS.items():
            for scenario, (_, marker) in SCENARIOS.items():
                subset = points.loc[(points.dataset == crop) & (points.scenario == scenario)]
                axis.scatter(subset[field], subset.gepnet, c=color, marker=marker, s=70,
                             edgecolors="#222222", linewidths=0.7, alpha=0.9)
        axis.set_xlabel(label)
        axis.set_ylabel("PCC")
        axis.grid(alpha=0.25)
    handles = [Line2D([], [], linestyle="none", marker="o", markerfacecolor=color,
                      markeredgecolor="#222222", label=label) for label, color in CROPS.values()]
    handles.extend(Line2D([], [], linestyle="none", marker=marker, color="#888888", label=label)
                   for label, marker in SCENARIOS.values())
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for extension in ("pdf", "png"):
        fig.savefig(args.output_dir / f"Figure_4D.{extension}", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
