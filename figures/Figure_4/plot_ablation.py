#!/usr/bin/env python3
"""Plot the FIP ablation PCC differences printed in Figure 4B."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
VARIANTS = {
    "no_G": "w/o G", "no_GxE": "w/o G×E", "no_D": "w/o D", "no_H": "w/o H",
    "no_CA": "w/o CA", "no_environment_head": "w/o Env. head",
    "no_G_and_GxE": "w/o G, G×E", "no_D_and_H": "w/o D, H",
}
TRAITS = {
    "yield": "Yield", "height": "Height", "protein": "Protein",
    "spike_count_final": "Spike count", "height_max_growth_rate": "HGR",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "data/ablation_panel_display_values.csv")
    parser.add_argument("--output", type=Path, default=HERE / "Figure_4B.pdf")
    args = parser.parse_args()
    table = pd.read_csv(args.input)
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.8), layout="constrained")
    for axis, (scenario, title) in zip(axes, (("ENV", "EnvGen"), ("G_AND_E", "G&EGen"))):
        values = table.loc[table.scenario == scenario].set_index("trait").loc[list(TRAITS), list(VARIANTS)].to_numpy()
        heatmap = axis.imshow(values, cmap="RdBu_r", vmin=-0.3, vmax=0.3, aspect="auto")
        axis.set_yticks(range(len(TRAITS)), labels=TRAITS.values())
        axis.set_xticks(range(len(VARIANTS)), labels=VARIANTS.values(), rotation=35, ha="right")
        axis.set_title(title)
        for (i, j), value in pd.DataFrame(values).stack().items():
            axis.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if abs(value) > 0.20 else "black")
    fig.colorbar(heatmap, ax=axes, location="bottom", label="PCC change vs full model", shrink=0.72)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
