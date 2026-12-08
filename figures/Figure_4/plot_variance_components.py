#!/usr/bin/env python3
"""Plot genetic, environmental, G×E and residual variance shares."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 16, "axes.titlesize": 22, "axes.labelsize": 19,
                     "xtick.labelsize": 16, "ytick.labelsize": 16})
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent

FULL = {"yield": "Yield", "height": "Height", "protein": "Protein",
        "spike_count_final": "Spike count", "height_max_growth_rate": "Height max growth rate",
        "GY": "Yield", "PH": "Plant height", "FT": "Flowering time",
        "GTW": "Test weight", "GM": "Grain moisture"}
ORDER = ["G_prop", "E_prop", "GxE_prop", "e_prop"]
COLORS = {"G_prop": "#4C72B0", "E_prop": "#DD8452", "GxE_prop": "#55A868", "e_prop": "#C8C8C8"}
LEG = {"G_prop": "Genetic", "E_prop": "Environment", "GxE_prop": "G\u00d7E", "e_prop": "Error"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "data/variance_components_wheat5_maize5.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    var = pd.read_csv(args.input)
    blocks = []
    for ds, tag in [("Wheat", "Wheat (FIP)"), ("Maize", "Maize (G2F)")]:
        sub = var[var.dataset == ds].sort_values("G_prop").reset_index(drop=True)
        for _, r in sub.iterrows():
            vals = np.array([float(r[k]) for k in ORDER], dtype=float)
            vals = vals / vals.sum()
            blocks.append({"tag": tag, "trait": FULL[r["trait"]], "vals": vals})

    x = np.arange(len(blocks))
    bottom = np.zeros(len(blocks))
    fig, ax = plt.subplots(figsize=(12.8, 5.05), constrained_layout=True)  # ar ~2.33 to match Fig4A row
    for j, k in enumerate(ORDER):
        ax.bar(x, [b["vals"][j] for b in blocks], bottom=bottom, width=0.62,
               color=COLORS[k], edgecolor="white", linewidth=0.5)
        bottom += np.array([b["vals"][j] for b in blocks])

    ax.set_xticks(x)
    ax.set_xticklabels([b["trait"] for b in blocks], rotation=28, ha="right")
    ax.set_ylabel("Variance proportion")
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.2, linewidth=0.4)

    ax.axvline(4.5, color="black", linewidth=1.2)   # solid divider between the two species
    for tag, xc in [("Wheat (FIP)", 2), ("Maize (G2F)", 7)]:
        ax.text(xc, 1.02, tag, ha="center", va="bottom", fontsize=19)

    handles = [Patch(facecolor=COLORS[k], label=LEG[k]) for k in ORDER]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False,
               fontsize=17, bbox_to_anchor=(0.5, -0.085))
    for ext in ("png", "pdf"):
        fig.savefig(args.output_dir / f"Figure_4C.{ext}",
                    dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)



if __name__ == "__main__":
    main()
