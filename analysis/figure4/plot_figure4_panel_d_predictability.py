#!/usr/bin/env python3
"""Plot the FIP-only Figure 4 predictability panel for GEPNet."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


FIP_TRAITS = ["yield", "height", "protein", "spike_count_final", "height_max_growth_rate"]
FACTORS = [
    ("H2", "H$^2$ (entry)"),
    ("E", "Environment variance share"),
    ("GxE", "G$\\times$E variance share"),
    ("e", "Error variance share"),
]
FIP_COLOR = "#C49A3C"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variance-csv", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    variance = pd.read_csv(args.variance_csv)
    if "dataset" in variance.columns:
        variance = variance.loc[variance["dataset"].eq("Wheat")]
    variance = variance[["trait", "H2_entry", "E_prop", "GxE_prop", "e_prop"]].copy()

    rows = []
    files = [
        ("EnvGen", "example_fip_environment_holdout_metrics.csv"),
        ("G&EGen", "example_fip_joint_holdout_metrics.csv"),
    ]
    for protocol, filename in files:
        metrics = pd.read_csv(args.metrics_dir / filename)
        if "model" in metrics.columns:
            metrics = metrics.loc[metrics["model"].eq("Ours")]
        metrics = metrics.set_index("trait")
        for trait in FIP_TRAITS:
            if trait not in metrics.index:
                continue
            current = variance.loc[variance["trait"].eq(trait)]
            if current.empty:
                continue
            component = current.iloc[0]
            rows.append({
                "trait": trait,
                "protocol": protocol,
                "pcc": float(metrics.loc[trait, "pcc_mean"]),
                "H2": float(component["H2_entry"]),
                "E": float(component["E_prop"]),
                "GxE": float(component["GxE_prop"]),
                "e": float(component["e_prop"]),
            })

    points = pd.DataFrame(rows)
    if len(points) != 10:
        raise ValueError(f"Expected ten FIP trait–protocol points, found {len(points)}")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 16,
        "axes.labelsize": 19,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.9))
    for ax, (key, label) in zip(axes.ravel(), FACTORS, strict=True):
        for protocol, marker in (("EnvGen", "o"), ("G&EGen", "^")):
            subset = points.loc[points["protocol"].eq(protocol)]
            ax.scatter(
                subset[key],
                subset["pcc"],
                s=70,
                facecolor=FIP_COLOR,
                marker=marker,
                edgecolor="#222222",
                linewidth=0.7,
                alpha=0.9,
                label=protocol,
            )
        ax.set_xlabel(label)
        ax.set_ylabel("PCC")
        ax.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(
            args.output_dir / f"figure4_predictability_fip.{extension}",
            dpi=600 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()

