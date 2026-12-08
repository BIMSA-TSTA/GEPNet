#!/usr/bin/env python3
"""Re-plot Fig 5C/5D (FIP) and Fig S5C/S5D (G2F) matching the exact visual conventions
of original fig5.tif / s5.tif:
- 5C / S5C: colorbar exact same height as heatmap, no title, colorbar label "Signed Integrated Hessians",
  y-axis label "SNP", original env abbreviations, larger regular (non-bold) fonts.
- 5D / S5D: matching original scatter + diamond-mean style, y-axis "Signed IH",
  no super-title, single shared horizontal "Dosage class 0 / 1 / 2" legend at bottom, larger fonts.
"""
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "results"
FIP_DIR = DATA / "fip_hgr"
G2F_DIR = DATA / "g2f_ft"

DOSAGE_COLORS = {0: "#2B7BBA", 1: "#E69F00", 2: "#2CA05A"}


def fip_env_short(name: str) -> str:
    s = str(name)
    s = s.replace("temperature_soil_", "TSoil_")
    s = s.replace("temperature_air_", "Tair_")
    s = s.replace("humidity_relative_", "RH_")
    s = s.replace("humidity_air_", "RH_")
    s = s.replace("irradiance_solar_", "Rad_")
    s = s.replace("precipitation_", "P_")
    s = s.replace("__", "_")
    s = s.replace("missing_rate", "missing")
    return s


def g2f_env_short(name: str) -> str:
    s = str(name)
    if s.startswith("weather_"):
        s = s[len("weather_"):]
    elif s.startswith("soil_"):
        s = "Soil_" + s[len("soil_"):]
    s = s.replace("Soil_Mehlich P-III ppm P_mean", "Soil_MehlichP_mean")
    s = s.replace("ALLSKY_SFC_SW_DWN_mean", "SolarRad_mean")
    s = s.replace("PRECTOTCORR_mean", "Precip_mean")
    s = s.replace("Soil_WDRF Buffer pH_mean", "Soil_WDRF_pH_mean")
    return s


def nice_env_xlabel(name: str) -> str:
    mapping = {
        "temperature_air_200cm__frost_hours": "Air temperature, 200 cm\nfrost hours",
        "irradiance_solar_200cm__median": "Solar irradiance, 200 cm\nmedian",
        "temperature_air_10cm__p10": "Air temperature, 10 cm\n10th percentile",
        "temperature_air_200cm__p10": "Air temperature, 200 cm\n10th percentile",
        "weather_RH2M_mean": "Relative humidity (2 m)\nmean",
        "soil_% Sand_mean": "Soil: % Sand\nmean",
        "weather_T2M_mean": "Air temperature (2 m)\nmean",
    }
    return mapping.get(str(name), str(name).replace("__", "\n").replace("_", " "))


def plot_heatmap(csv_path: Path, marker_path: Path, out_stem: Path, short_fn, top_k: int | None = None,
                 exclude_env_cols: set[str] | None = None, exclude_snps: set[int] | None = None):
    exclude_env_cols = exclude_env_cols or set()
    exclude_snps = exclude_snps or set()
    with csv_path.open() as f:
        r = csv.DictReader(f)
        cols = r.fieldnames
        meta = {"snp_index", "mean_abs_ih_across_primary_factors"}
        env_cols = [c for c in cols if c not in meta and c not in exclude_env_cols]
        rows = [row for row in r if int(float(row["snp_index"])) not in exclude_snps]

    if top_k is not None:
        rows = rows[:min(top_k, len(rows))]

    snps = [int(float(row["snp_index"])) for row in rows]
    mat = np.array([[float(row[c]) for c in env_cols] for row in rows], dtype=float)
    vmax = float(np.nanpercentile(np.abs(mat), 99)) if mat.size else 1.0
    if vmax <= 0:
        vmax = float(np.nanmax(np.abs(mat))) or 1.0

    snp_map = {s: i for i, s in enumerate(snps)}
    env_map = {e: j for j, e in enumerate(env_cols)}

    xs, ys = [], []
    with marker_path.open() as f:
        for row in csv.DictReader(f):
            s = int(float(row["snp_index"]))
            e = str(row["environment_factor"])
            if s in snp_map and e in env_map:
                ys.append(snp_map[s])
                xs.append(env_map[e])

    n_rows, n_cols = mat.shape
    # Keep canvas compact and maximize font-to-figure ratio without overlap
    if n_cols >= 45:
        fig_w, fig_h = 15.2, 11.4
        xtick_fs, ytick_fs = 14.2, 13.8
    else:
        fig_w, fig_h = 13.0, 12.6
        xtick_fs, ytick_fs = 15.0, 13.4

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")

    if xs:
        ax.scatter(xs, ys, s=64, facecolors="white", edgecolors="black", linewidths=1.3, label="HSS", zorder=4)

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([f"SNP{s + 1:05d}" for s in snps], fontsize=ytick_fs)
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([short_fn(c) for c in env_cols], rotation=90, ha="center", fontsize=xtick_fs)
    ax.set_ylabel("SNP", fontsize=22.0, labelpad=10)

    # Horizontal colorbar directly above heatmap, exact same width as heatmap
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("top", size="3.2%", pad=0.22)
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("Signed Integrated Hessians", fontsize=21.0, labelpad=10)
    cbar.ax.tick_params(labelsize=16.5, pad=4)
    cbar.ax.xaxis.get_offset_text().set_fontsize(15.5)

    if xs:
        ax.legend(loc="upper right", frameon=True, framealpha=0.88, edgecolor="none", fontsize=18.0, handletextpad=0.35)

    fig.tight_layout()
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap: {out_stem.with_suffix('.png')}")


def plot_representatives(rec_gz: Path, sel_csv: Path, out_stem: Path):
    with sel_csv.open() as f:
        sel = sorted(list(csv.DictReader(f)), key=lambda x: int(x["panel_order"]))

    # Group records by (snp_alias, environment_factor, dosage)
    grouped = {}
    with gzip.open(rec_gz, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = int(float(row["genotype_012"]))
            if d not in (0, 1, 2):
                continue
            key = (row["snp_alias"], row["environment_factor"], d)
            grouped.setdefault(key, []).append((float(row["environment_value"]), float(row["signed_ih"])))

    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.4), dpi=300)
    axes_flat = axes.ravel()
    rng = np.random.default_rng(3407)

    for idx, row in enumerate(sel[:4]):
        ax = axes_flat[idx]
        alias = row["snp_alias"]
        gene = row["gene_symbol"]
        env_name = row["environment_factor"]

        # Compute x-span for subtle horizontal jitter so overlapping env columns are legible
        all_x = []
        for d in (0, 1, 2):
            pts = grouped.get((alias, env_name, d), [])
            all_x.extend([p[0] for p in pts])
        x_span = (max(all_x) - min(all_x)) if all_x else 1.0
        jitter_sd = 0.004 * x_span if x_span > 0 else 0.0

        for d in (0, 1, 2):
            pts = grouped.get((alias, env_name, d), [])
            if not pts:
                continue
            arr = np.asarray(pts, dtype=float)
            color = DOSAGE_COLORS[d]
            xj = arr[:, 0] + rng.normal(0.0, jitter_sd, size=len(arr))
            ax.scatter(xj, arr[:, 1], s=22, alpha=0.30, color=color, edgecolors="none", zorder=2)

            # Mean per unique environment value
            uniq_x = np.unique(arr[:, 0])
            mean_y = np.array([arr[arr[:, 0] == ux, 1].mean() for ux in uniq_x])
            ax.plot(uniq_x, mean_y, color=color, linewidth=2.4, zorder=3)
            ax.scatter(uniq_x, mean_y, s=64, marker="D", color=color, edgecolors="white", linewidths=1.0, zorder=4)

        ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0, alpha=0.8, zorder=1)
        ax.set_title(f"{alias} · {gene}", fontsize=20.0, loc="left", pad=12)
        ax.set_xlabel(nice_env_xlabel(env_name), fontsize=18.5, labelpad=8)
        ax.set_ylabel("Signed IH", fontsize=19.0, labelpad=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="both", labelsize=16.5)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        ax.yaxis.get_offset_text().set_fontsize(15.5)
        ax.grid(axis="y", alpha=0.22, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Single shared legend bar centered at the bottom
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=DOSAGE_COLORS[d],
                   markersize=12.5, label=f"Dosage class {d}")
        for d in (0, 1, 2)
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.03),
               ncol=3, frameon=False, fontsize=19.0, handletextpad=0.45, columnspacing=2.2)

    fig.tight_layout(rect=[0.0, 0.055, 1.0, 1.0], h_pad=2.6, w_pad=2.6)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved representatives: {out_stem.with_suffix('.png')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "axes.titleweight": "normal",
        "axes.linewidth": 1.0,
    })

    # FIP 5C & 5D (exclude non-biological sensor missing-rate column and its 1 assigned SNP08194 -> 43 SNPs x 52 physical features)
    plot_heatmap(
        FIP_DIR / "Fig5C_final_signed_IH.csv",
        FIP_DIR / "biological_summary_candidates.csv",
        output_dir / "Figure_5C_FIP_HGR",
        fip_env_short,
        top_k=None,
        exclude_env_cols={"humidity_air_10cm__missing_rate"},
        exclude_snps={8193},
    )
    plot_representatives(
        FIP_DIR / "figure_5d_record_ih.csv.gz",
        FIP_DIR / "figure_5d_representatives.csv",
        output_dir / "Figure_5D_FIP_HGR",
    )

    # G2F S5C & S5D
    plot_heatmap(
        G2F_DIR / "FigS5C_final_signed_IH.csv",
        G2F_DIR / "biological_summary_candidates.csv",
        output_dir / "Figure_S5C_G2F_FT",
        g2f_env_short,
        top_k=50,
    )
    plot_representatives(
        G2F_DIR / "g2f_ft_GxE_record_values_background128_three_stage.csv.gz",
        G2F_DIR / "representative_selection.csv",
        output_dir / "Figure_S5D_G2F_FT",
    )


if __name__ == "__main__":
    main()
