#!/usr/bin/env python3
"""Publication redraw of the finalized G2F-FT Figure 5.

This module is plotting-only. It reuses the completed first-order
GradientSHAP, signed Integrated-Hessian, strict-HSS and record-level
attribution tables. It does not train a model or recompute attributions,
bootstrap stability, permutations or HSS membership.

Layout:
  A  genome-wide SNP first-order GradientSHAP
  B  environmental first-order GradientSHAP lollipop plot
  C  signed SNP-by-environment Integrated-Hessian heatmap
  D  record-level signed-IH dependence for candidates 1, 2, 3 and 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


REVISION = "2026-09-12-g2f-ft-fig5-colourbar-above-v40"
EXPECTED_SNPS = 427_478
EXPECTED_FACTORS = 34
EXPECTED_RECORDS = 16_200
SELECTED_D_ORDERS = (1, 2, 3, 6)
B_LABEL_RESERVE_FRACTION = 0.34

TEXT = "#18222C"
GRID = "#D8E0E7"
TOP_COLOUR = "#C9252D"
CHROMOSOME_COLOURS = ("#1686C4", "#F57C00", "#7042B2")
GENOTYPE_COLOURS = {0: "#3478BD", 1: "#E6A632", 2: "#39A866"}
FAMILY_COLOURS = {
    "Air temperature": "#D55E00",
    "Humidity": "#0072B2",
    "Precipitation": "#009E73",
    "Solar irradiance": "#E69F00",
    "Wind": "#697BC5",
    "Pressure": "#7B61A8",
    "Soil": "#CC79A7",
    "Other": "#6C757D",
}

PRETTY_FACTORS = {
    "weather_T2MWET_mean": "Wet-bulb temperature\nmean",
    "weather_QV2M_mean": "Specific humidity\nmean",
    "weather_RH2M_mean": "Relative humidity\nmean",
    "weather_T2M_max": "Air temperature\nmaximum",
    "weather_ALLSKY_SFC_SW_DWN_mean": "Solar irradiance\nmean",
    "weather_PS_mean": "Surface pressure\nmean",
    "weather_T2MDEW_mean": "Dew-point temperature\nmean",
    "weather_WS2M_mean": "Wind speed\nmean",
    "weather_T2M_min": "Air temperature\nminimum",
    "weather_T2M_mean": "Air temperature\nmean",
    "weather_PRECTOTCORR_mean": "Precipitation\nmean",
    "soil_Mehlich P-III ppm P_mean": "Mehlich-III phosphorus (ppm)\nmean",
    "soil_WDRF Buffer pH_mean": "WDRF buffer pH\nmean",
}


def _truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _snp_alias(index: int) -> str:
    return f"SNP{int(index) + 1:06d}"


def _short_factor(name: str) -> str:
    replacements = {
        "weather_": "",
        "soil_": "Soil_",
        "ALLSKY_SFC_SW_DWN": "SolarRad",
        "PRECTOTCORR": "Precip",
        "Mehlich P-III ppm P": "MehlichP",
        "WDRF Buffer pH": "WDRF_pH",
    }
    value = str(name)
    for old, new in replacements.items():
        value = value.replace(old, new)
    return value


def _pretty_factor(name: str, *, multiline: bool = False) -> str:
    value = str(name)
    if value in PRETTY_FACTORS:
        if multiline:
            return PRETTY_FACTORS[value]
        return PRETTY_FACTORS[value].replace("\n", " — ")
    label = value.replace("weather_", "").replace("soil_", "Soil: ")
    return label.replace("_mean", " — mean").replace("_", " ")


def _factor_family(name: str) -> str:
    value = str(name)
    if value.startswith("soil_"):
        return "Soil"
    if "PRECTOT" in value:
        return "Precipitation"
    if "ALLSKY" in value:
        return "Solar irradiance"
    if "WS2M" in value:
        return "Wind"
    if "PS_" in value:
        return "Pressure"
    if any(token in value for token in ("QV2M", "RH2M", "T2MDEW")):
        return "Humidity"
    if value.startswith("weather_"):
        return "Air temperature"
    return "Other"


def _panel_letter(ax: plt.Axes, letter: str, *, x: float = -0.07, y: float = 1.04) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes, ha="left", va="bottom",
        fontsize=20, fontweight="bold", color="#111111", clip_on=False,
    )


def _genome_coordinates(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, list[tuple[float, str]], np.ndarray]:
    chrom_col = next((x for x in ("chrom", "chr", "chromosome") if x in frame.columns), None)
    if chrom_col is None:
        x = np.arange(len(frame), dtype=float)
        return x, [], np.zeros(len(frame), dtype=int)
    chrom = frame[chrom_col].astype(str).to_numpy()
    order = list(dict.fromkeys(chrom.tolist()))
    pos_col = next((x for x in ("pos", "position", "bp", "start") if x in frame.columns), None)
    coordinate = np.empty(len(frame), dtype=float)
    colour = np.empty(len(frame), dtype=int)
    ticks: list[tuple[float, str]] = []
    offset = 0.0
    for chrom_index, chromosome in enumerate(order):
        idx = np.flatnonzero(chrom == chromosome)
        if pos_col is None:
            local = np.arange(len(idx), dtype=float)
        else:
            raw = pd.to_numeric(frame.iloc[idx][pos_col], errors="coerce").to_numpy(float)
            good = np.isfinite(raw) & (raw >= 0)
            if good.sum() >= 2:
                local = raw.copy()
                if not good.all():
                    fallback = np.linspace(float(np.nanmin(raw[good])), float(np.nanmax(raw[good])), len(idx))
                    local[~good] = fallback[~good]
                local -= float(np.min(local))
            else:
                local = np.arange(len(idx), dtype=float)
        span = max(float(np.max(local)) if len(local) else 0.0, 1.0)
        coordinate[idx] = offset + local
        colour[idx] = chrom_index % len(CHROMOSOME_COLOURS)
        ticks.append((offset + span / 2.0, str(chromosome).replace("chr", "")))
        offset += span + max(span * 0.022, 1.0)
    return coordinate, ticks, colour


def plot_a(ax: plt.Axes, base: Path) -> dict[str, Any]:
    frame = pd.read_csv(base / "gradient_shap_genomewide_scores.csv", low_memory=False)
    if len(frame) != EXPECTED_SNPS:
        raise ValueError(f"expected {EXPECTED_SNPS} SNPs, found {len(frame)}")
    y_col = "material_mean_abs_shap" if "material_mean_abs_shap" in frame.columns else "mean_abs_shap"
    y = pd.to_numeric(frame[y_col], errors="raise").to_numpy(float)
    x, ticks, chromosome_group = _genome_coordinates(frame)
    point_colours = [CHROMOSOME_COLOURS[int(value)] for value in chromosome_group]

    ax.scatter(
        x, y, s=2.2, c=point_colours, alpha=0.76,
        linewidths=0, rasterized=True, zorder=2,
    )
    top = np.argsort(-y, kind="stable")[:10]
    ax.scatter(
        x[top], y[top], s=38, facecolors=TOP_COLOUR, edgecolors="white",
        linewidths=0.75, zorder=5,
    )
    # G2F's ten leading signals include several tight linkage clusters.
    offsets = [(0, -23), (11, 18), (25, 38), (-12, 19), (25, -12),
               (-25, -22), (25, 8), (-18, 20), (-25, -43), (-25, -32)]
    for rank, (index, offset) in enumerate(zip(top, offsets), start=1):
        x_fraction = (float(x[index]) - float(np.min(x))) / max(float(np.ptp(x)), 1.0)
        if x_fraction > 0.82:
            offset = (-9, offset[1])
        elif x_fraction < 0.12:
            offset = (9, offset[1])
        alias = _snp_alias(int(frame.iloc[index]["snp_index"]))
        ax.annotate(
            alias, (x[index], y[index]), xytext=offset, textcoords="offset points",
            ha="right" if offset[0] < 0 else "left",
            va="bottom" if offset[1] > 0 else "top",
            fontsize=9.8, color="#7E1019", fontweight="semibold",
            arrowprops={"arrowstyle": "-", "color": "#A8AFB6", "lw": 0.55},
            annotation_clip=True, zorder=6,
        )

    if ticks:
        ax.set_xticks([value for value, _ in ticks], [label for _, label in ticks])
    ax.set_xlabel("Chromosome", fontsize=14)
    ax.set_ylabel("Mean |GradientSHAP|", fontsize=14)
    ax.tick_params(axis="x", labelsize=10.5, length=3)
    ax.tick_params(axis="y", labelsize=11.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="both", color=GRID, linewidth=0.60, alpha=0.72)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=min(0.0, float(np.nanmin(y))), top=float(np.nanmax(y)) * 1.22)
    ax.spines[["top", "right"]].set_visible(False)
    _panel_letter(ax, "A")
    return {
        "value_column": y_col,
        "top10_aliases": [_snp_alias(int(frame.iloc[index]["snp_index"])) for index in top],
    }


def _load_environment_scores(base: Path) -> pd.DataFrame:
    frame = pd.read_csv(base / "environment_gradient_shap_scores_v23.csv", low_memory=False)
    required = {"environment_factor", "material_mean_abs_shap"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"environment GradientSHAP table lacks {sorted(missing)}")
    primary = frame.copy()
    primary["material_mean_abs_shap"] = pd.to_numeric(primary["material_mean_abs_shap"], errors="raise")
    if len(primary) != EXPECTED_FACTORS:
        raise ValueError(f"expected {EXPECTED_FACTORS} environmental factors, found {len(primary)}")
    return primary.sort_values("material_mean_abs_shap", ascending=False, kind="stable")


def plot_b(ax: plt.Axes, base: Path, top_n: int) -> list[str]:
    primary = _load_environment_scores(base)
    shown = primary.head(int(top_n)).iloc[::-1].copy().reset_index(drop=True)
    values = shown["material_mean_abs_shap"].to_numpy(float)
    maximum = max(float(np.max(values)), 1.0e-30)
    y = np.arange(len(shown), dtype=float)
    families = shown["environment_factor"].map(_factor_family)
    point_colours = [FAMILY_COLOURS[str(value)] for value in families]

    for row in range(len(shown)):
        if row % 2 == 0:
            ax.axhspan(row - 0.46, row + 0.46, color="#F6F8FA", zorder=0)
    ax.hlines(y, 0.0, values, colors=point_colours, linewidth=2.4, alpha=0.80, zorder=2)
    ax.scatter(
        values, y, s=96, c=point_colours, edgecolors="white",
        linewidths=1.0, zorder=4,
    )
    ax.scatter(
        values, y, s=96, facecolors="none", edgecolors="#34414D",
        linewidths=0.45, zorder=5,
    )
    ax.set_yticks(y, [_pretty_factor(value) for value in shown["environment_factor"]])
    ax.set_xlabel("Mean |SHAP|", fontsize=14)
    ax.tick_params(axis="y", length=0, pad=6, labelsize=11.5)
    ax.tick_params(axis="x", labelsize=11.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}"))
    ax.set_xlim(0.0, maximum * 1.10)
    ax.set_ylim(-0.65, len(shown) - 0.35)
    ax.grid(axis="x", color=GRID, linewidth=0.70, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)

    label_pad = maximum * 0.014
    for value, row in zip(values, y):
        ax.text(
            float(value) + label_pad, float(row), f"{float(value):.3f}",
            va="center", ha="left", fontsize=10.4, color=TEXT,
        )
    present = set(families.astype(str))
    family_order = [name for name in FAMILY_COLOURS if name in present]
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=6.2,
               markerfacecolor=FAMILY_COLOURS[name], markeredgecolor="#34414D",
               markeredgewidth=0.4, label=name)
        for name in family_order
    ]
    ax.legend(
        handles=handles, ncol=2, loc="lower right",
        bbox_to_anchor=(0.995, 0.025), borderaxespad=0.0,
        frameon=True, framealpha=0.94, facecolor="white", edgecolor="#D2D9DF",
        fontsize=9.6, handletextpad=0.3, columnspacing=0.8, borderpad=0.45,
    )
    # The axis itself occupies the rightmost 66% of the original B cell.
    # Position the panel letter at the left edge of that full cell rather
    # than at the shortened plotting frame.
    _panel_letter(ax, "B", x=-0.60, y=1.07)
    return primary["environment_factor"].astype(str).tolist()


def plot_c(
    fig: plt.Figure,
    ax: plt.Axes,
    colourbar_ax: plt.Axes,
    base: Path,
    branch: Path,
    factor_order: list[str],
) -> dict[str, Any]:
    heat = pd.read_csv(branch / "top50_screened_snp_IH_heatmap_signed.csv", low_memory=False)
    metadata = {"snp_index", "mean_abs_ih_across_primary_factors"}
    available = [name for name in heat.columns if name not in metadata]
    ordered = [name for name in factor_order if name in available]
    ordered += [name for name in available if name not in set(ordered)]
    if len(ordered) != EXPECTED_FACTORS:
        raise ValueError(f"heatmap contains {len(ordered)} of {EXPECTED_FACTORS} expected factors")
    matrix = heat[ordered].to_numpy(float)
    bound = float(np.nanquantile(np.abs(matrix), 0.995)) if matrix.size else 1.0
    if not np.isfinite(bound) or bound <= 0:
        bound = 1.0
    image = ax.imshow(
        matrix, aspect="auto", interpolation="nearest", cmap="RdBu_r",
        norm=colors.TwoSlopeNorm(vcenter=0.0, vmin=-bound, vmax=bound),
    )
    aliases = [_snp_alias(int(value)) for value in heat["snp_index"]]
    ax.set_yticks(np.arange(len(heat)), aliases)
    ax.set_xticks(np.arange(len(ordered)), [_short_factor(value) for value in ordered], rotation=90)
    ax.tick_params(axis="y", labelsize=8.3, length=2.5, pad=2)
    ax.tick_params(axis="x", labelsize=7.6, length=2.0, pad=2)
    ax.set_ylabel("SNP", fontsize=13)

    candidates = pd.read_csv(branch / "HSSI_candidates.csv", low_memory=False)
    row_lookup = {int(value): i for i, value in enumerate(heat["snp_index"])}
    col_lookup = {str(value): i for i, value in enumerate(ordered)}
    xs: list[int] = []
    ys: list[int] = []
    for row in candidates.itertuples(index=False):
        row_index = row_lookup.get(int(row.snp_index))
        col_index = col_lookup.get(str(row.environment_factor))
        if row_index is not None and col_index is not None:
            xs.append(col_index)
            ys.append(row_index)
    if xs:
        ax.scatter(
            xs, ys, s=36, marker="o", facecolors="white", edgecolors="#20252B",
            linewidths=0.70, alpha=1.0, zorder=4,
        )
        hss_handle = Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor="white",
            markeredgecolor="#20252B", markeredgewidth=0.7, markersize=6.5,
            label="HSS",
        )
        ax.legend(handles=[hss_handle], loc="upper right", fontsize=9.5, frameon=False)

    colourbar = fig.colorbar(image, cax=colourbar_ax, orientation="horizontal")
    colourbar.set_label("Signed Integrated Hessians", fontsize=11.5, labelpad=3)
    colourbar.ax.xaxis.set_label_position("top")
    colourbar.ax.xaxis.set_ticks_position("top")
    colourbar.ax.tick_params(
        labelsize=9.5, pad=2, labeltop=True, labelbottom=False,
        top=True, bottom=False,
    )
    _panel_letter(ax, "C", x=-0.055, y=1.105)
    return {"displayed_hss_circles": int(len(xs)), "colour_limit": bound}


def _stable_jitter(sample_index: np.ndarray, width: float) -> np.ndarray:
    values = np.asarray(sample_index, dtype=np.uint64)
    hashed = values * np.uint64(11400714819323198485) + np.uint64(3407)
    unit = (hashed % np.uint64(1_000_003)).astype(float) / 1_000_002.0
    return (unit - 0.5) * float(width)


def _raw_plot_data(source: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    data = source.loc[
        source["genotype_012"].isin([0, 1, 2])
        & pd.to_numeric(source["signed_ih"], errors="coerce").notna()
    ].copy()
    raw = pd.to_numeric(data["raw_value"], errors="coerce")
    if not raw.notna().any():
        raise ValueError(f"no raw values available for {data['environment_factor'].iloc[0]}")
    environment_column = "environment_id" if "environment_id" in data.columns else "env_label"
    excluded = sorted(data.loc[raw.isna(), environment_column].astype(str).unique().tolist())
    data = data.loc[raw.notna()].copy()
    data["x_raw"] = pd.to_numeric(data["raw_value"], errors="raise")
    return data.sort_values(["x_raw", "sample_index"], kind="stable"), excluded


def draw_d_candidate(ax: plt.Axes, source: pd.DataFrame, order: int) -> dict[str, Any]:
    data, excluded = _raw_plot_data(source)
    x = data["x_raw"].to_numpy(float)
    y = pd.to_numeric(data["signed_ih"], errors="raise").to_numpy(float)
    span = max(float(np.ptp(x)), 1.0)
    x_offset = {0: -0.014 * span, 1: 0.0, 2: 0.014 * span}
    for genotype in (2, 1, 0):
        group = data.loc[data["genotype_012"].eq(genotype)].copy()
        if group.empty:
            continue
        display_x = (
            group["x_raw"].to_numpy(float) + x_offset[genotype]
            + _stable_jitter(group["sample_index"].to_numpy(np.int64), span * 0.018)
        )
        ax.scatter(
            display_x, group["signed_ih"], s=10,
            color=GENOTYPE_COLOURS[genotype], alpha=0.18 if genotype != 1 else 0.30,
            edgecolors="none", rasterized=True, zorder=3,
        )
        medians = group.groupby("x_raw", as_index=False)["signed_ih"].median().sort_values("x_raw")
        material_n = int(group["material_id"].astype(str).nunique())
        if material_n >= 15 and len(medians) >= 2:
            median_x = medians["x_raw"].to_numpy(float) + x_offset[genotype]
            ax.plot(
                median_x, medians["signed_ih"], color=GENOTYPE_COLOURS[genotype],
                lw=1.5, alpha=0.95, zorder=4,
            )
            ax.scatter(
                median_x, medians["signed_ih"], marker="D", s=34,
                color=GENOTYPE_COLOURS[genotype], edgecolors="white",
                linewidths=0.55, zorder=5,
            )

    limit = max(float(np.nanmax(np.abs(y))) * 1.08, 1.0e-12)
    ax.set_ylim(-limit, limit)
    ax.axhline(0.0, color="#59636E", lw=0.85, linestyle="--", alpha=0.78, zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.60, alpha=0.78)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9.8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    factor = str(data["environment_factor"].iloc[0])
    alias = str(data["snp_alias"].iloc[0])
    gene = str(data["gene_symbol"].iloc[0])
    ax.set_xlabel(_pretty_factor(factor, multiline=True), fontsize=10.5, labelpad=4)
    ax.text(
        0.012, 0.985, f"{alias} · {gene}", transform=ax.transAxes,
        ha="left", va="top", fontsize=10.4, fontweight="bold", color=TEXT,
    )
    return {
        "candidate_order": int(order),
        "snp_alias": alias,
        "environment_factor": factor,
        "gene_symbol": gene,
        "records_plotted": int(len(data)),
        "excluded_missing_raw_environments": excluded,
    }


def plot_d(
    fig: plt.Figure,
    d_cell: Any,
    root: Path,
    config_path: Path,
) -> list[dict[str, Any]]:
    record_path = (
        root / "results/g2f_ft/fig5_explainable_background128_v38/"
        "G2F_Fig5D_10_GxE_record_values_background128_v38.csv.gz"
    )
    if not record_path.is_file():
        raise FileNotFoundError(
            f"missing completed G2F v38 record table: {record_path}\n"
            "Run the completed G2F v38 assembly once before this plotting-only script."
        )
    records = pd.read_csv(record_path, low_memory=False)
    config = pd.read_csv(config_path, low_memory=False, keep_default_na=False)
    chosen = config.loc[
        config["analysis"].eq("gxe_ih")
        & config["panel_order"].astype(int).isin(SELECTED_D_ORDERS)
    ].copy()
    chosen = chosen.sort_values("panel_order", kind="stable")
    if tuple(chosen["panel_order"].astype(int)) != SELECTED_D_ORDERS:
        raise ValueError("candidate configuration does not contain orders 1, 2, 3 and 6")

    selected_aliases = set(chosen["snp_alias"].astype(str))
    selected = records.loc[records["snp_alias"].astype(str).isin(selected_aliases)].copy()
    found_aliases = set(selected["snp_alias"].astype(str))
    if found_aliases != selected_aliases:
        raise ValueError(f"selected D aliases differ: expected {sorted(selected_aliases)}, found {sorted(found_aliases)}")
    counts = selected.groupby(["snp_alias", "environment_factor"], dropna=False).size()
    if not counts.eq(EXPECTED_RECORDS).all():
        raise ValueError(f"each selected D pair must contain {EXPECTED_RECORDS} records")

    dgrid = d_cell.subgridspec(
        3, 2, height_ratios=[1.0, 1.0, 0.075],
        hspace=0.25, wspace=0.20,
    )
    axes = [
        fig.add_subplot(dgrid[0, 0]), fig.add_subplot(dgrid[0, 1]),
        fig.add_subplot(dgrid[1, 0]), fig.add_subplot(dgrid[1, 1]),
    ]
    audits: list[dict[str, Any]] = []
    for ax, cfg in zip(axes, chosen.itertuples(index=False)):
        group = selected.loc[
            selected["snp_alias"].astype(str).eq(str(cfg.snp_alias))
            & selected["environment_factor"].astype(str).eq(str(cfg.environment_factor))
        ].copy()
        audits.append(draw_d_candidate(ax, group, int(cfg.panel_order)))
    # Keep the four dependence plots compact, but make each coordinate frame
    # slightly smaller so labels and scientific-notation offsets have more air.
    for ax in axes:
        box = ax.get_position()
        ax.set_position([
            box.x0 + box.width * 0.03,
            box.y0 + box.height * 0.04,
            box.width * 0.94,
            box.height * 0.92,
        ])
    for ax in (axes[0], axes[2]):
        ax.set_ylabel("Signed IH", fontsize=11.5)
    _panel_letter(axes[0], "D", x=-0.16, y=1.07)

    legend_ax = fig.add_subplot(dgrid[2, :])
    legend_ax.set_axis_off()
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=6.5,
               markerfacecolor=GENOTYPE_COLOURS[g], markeredgecolor="none",
               label=f"Genotype {g}")
        for g in (0, 1, 2)
    ]
    legend_ax.legend(
        handles=handles, loc="center", ncol=3, frameon=False,
        fontsize=10.5, handletextpad=0.4, columnspacing=1.4,
    )
    return audits


def _save_all(fig: plt.Figure, output: Path, dpi: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=int(dpi), bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")


def run(
    root: Path,
    *,
    dpi: int = 600,
    environment_top_n: int = 15,
    selection_csv: Path | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    base = root / "results/g2f_ft"
    branch = base / "gradshap_top1_snp_factor_hssi_global_label_top1_stable99_v25"
    config_path = (selection_csv or root / "config/G2F_FIG5_CANDIDATE_GALLERY_V38.csv").resolve()

    required = [
        base / "gradient_shap_genomewide_scores.csv",
        base / "environment_gradient_shap_scores_v23.csv",
        branch / "top50_screened_snp_IH_heatmap_signed.csv",
        branch / "HSSI_candidates.csv",
        config_path,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing finalized plotting inputs:\n" + "\n".join(missing))

    fig = plt.figure(figsize=(22.0, 13.5), facecolor="white")
    outer = fig.add_gridspec(
        2, 2,
        width_ratios=[1.28, 1.0],
        height_ratios=[0.78, 1.52],
        left=0.055, right=0.985, bottom=0.065, top=0.975,
        wspace=0.10, hspace=0.20,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    # Keep B's right boundary fixed while reserving 34% of its original cell
    # on the left for the long environmental-factor tick labels. This stops
    # those labels from intruding into panel A.
    b_box = ax_b.get_position()
    ax_b.set_position([
        b_box.x0 + b_box.width * B_LABEL_RESERVE_FRACTION,
        b_box.y0,
        b_box.width * (1.0 - B_LABEL_RESERVE_FRACTION),
        b_box.height,
    ])
    cgrid = outer[1, 0].subgridspec(
        3, 1, height_ratios=[0.045, 0.005, 1.0], hspace=0.0,
    )
    cbar_ax = fig.add_subplot(cgrid[0, 0])
    c_spacer = fig.add_subplot(cgrid[1, 0])
    c_spacer.set_axis_off()
    ax_c = fig.add_subplot(cgrid[2, 0])

    a_audit = plot_a(ax_a, base)
    factor_order = plot_b(ax_b, base, int(environment_top_n))
    c_audit = plot_c(fig, ax_c, cbar_ax, base, branch, factor_order)
    d_audit = plot_d(fig, outer[1, 1], root, config_path)

    output = base / "fig5_explainable_background128_v38/Figure5_G2F_FT_final_ABCD_candidates1236_v40"
    _save_all(fig, output, int(dpi))
    plt.close(fig)

    payload: dict[str, Any] = {
        "revision": REVISION,
        "status": "PASS",
        "plotting_only": True,
        "training_performed": False,
        "GradientSHAP_recomputed": False,
        "Integrated_Hessians_recomputed": False,
        "HSS_rerun": False,
        "permutation_rerun": False,
        "panel_A": a_audit,
        "panel_B_top_n": int(environment_top_n),
        "panel_C": c_audit,
        "panel_D_candidate_orders": list(SELECTED_D_ORDERS),
        "panel_D": d_audit,
        "outputs": [str(output.with_suffix(ext).resolve()) for ext in (".png", ".svg", ".pdf")],
        "dpi_png": int(dpi),
    }
    audit_path = base / "fig5_explainable_background128_v38/Figure5_G2F_FT_final_ABCD_candidates1236_v40_audit.json"
    audit_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--environment-top-n", type=int, default=15)
    parser.add_argument("--selection-csv", type=Path)
    args = parser.parse_args()
    run(
        args.root,
        dpi=args.dpi,
        environment_top_n=args.environment_top_n,
        selection_csv=args.selection_csv,
    )


if __name__ == "__main__":
    main()
