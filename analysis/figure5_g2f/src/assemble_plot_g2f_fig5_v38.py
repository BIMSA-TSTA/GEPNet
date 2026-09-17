#!/usr/bin/env python3
"""Merge G2F record attributions and draw the revised Fig. 5 outputs."""

from __future__ import annotations

import argparse
import json
import os
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from g2f_fig5_common_v38 import (
    ANALYSIS, EXPECTED_ENVIRONMENTS, EXPECTED_RECORDS, REVISION, base_dir,
    hss_dir, load_selection, output_dir, validate_gxe_against_hss, write_json,
)


GENOTYPE_COLOURS = {0: "#3478BD", 1: "#E6A632", 2: "#39A866"}
GRID = "#D7DEE5"
FACTOR_COLOURS = {
    "Air temperature": "#D97706",
    "Humidity": "#1485B5",
    "Precipitation": "#19A982",
    "Solar irradiance": "#E2A400",
    "Wind": "#697BC5",
    "Pressure": "#8B6AAB",
    "Soil": "#C874A0",
}


def save_all(fig: plt.Figure, stem: Path, dpi: int) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")


def snp_alias(index: int) -> str:
    return f"SNP{int(index) + 1:06d}"


def factor_category(value: str) -> str:
    name = str(value)
    if name.startswith("soil_"):
        return "Soil"
    if "PRECTOT" in name:
        return "Precipitation"
    if "ALLSKY" in name:
        return "Solar irradiance"
    if "WS2M" in name:
        return "Wind"
    if "PS_" in name:
        return "Pressure"
    if any(token in name for token in ("QV2M", "RH2M", "T2MDEW")):
        return "Humidity"
    return "Air temperature"


def pretty_factor(value: str) -> str:
    mapping = {
        "weather_T2MWET_mean": "Wet-bulb temperature — mean",
        "weather_QV2M_mean": "Specific humidity — mean",
        "weather_RH2M_mean": "Relative humidity — mean",
        "weather_T2M_max": "Air temperature — maximum",
        "weather_ALLSKY_SFC_SW_DWN_mean": "Solar irradiance — mean",
        "weather_PS_mean": "Surface pressure — mean",
        "weather_T2MDEW_mean": "Dew-point temperature — mean",
        "weather_WS2M_mean": "Wind speed — mean",
        "weather_T2M_min": "Air temperature — minimum",
        "weather_T2M_mean": "Air temperature — mean",
        "weather_PRECTOTCORR_mean": "Precipitation — mean",
        "soil_Mehlich P-III ppm P_mean": "Mehlich-III phosphorus (ppm) — mean",
        "soil_WDRF Buffer pH_mean": "WDRF buffer pH — mean",
    }
    if value in mapping:
        return mapping[value]
    label = str(value).replace("weather_", "").replace("soil_", "Soil: ")
    return label.replace("_mean", " — mean").replace("_", " ")


def genome_coordinates(frame: pd.DataFrame) -> tuple[np.ndarray, list[tuple[float, str]], np.ndarray]:
    chrom = frame["chrom"].astype(str).to_numpy()
    pos = pd.to_numeric(frame["pos"], errors="raise").to_numpy(float)
    x = np.empty(len(frame), dtype=float)
    ticks: list[tuple[float, str]] = []
    parity = np.empty(len(frame), dtype=int)
    offset = 0.0
    chromosomes = list(dict.fromkeys(chrom.tolist()))
    for order, name in enumerate(chromosomes):
        take = chrom == name
        local = pos[take]
        local_zero = local - float(np.nanmin(local))
        x[take] = offset + local_zero
        parity[take] = order % 2
        ticks.append((offset + float(np.nanmax(local_zero)) / 2.0, name))
        offset += float(np.nanmax(local_zero)) + 5_000_000.0
    return x, ticks, parity


def static_paths(root: Path, fixture: Path | None) -> tuple[Path, Path]:
    if fixture is not None:
        return fixture, fixture
    return base_dir(root), hss_dir(root)


def plot_a(ax: plt.Axes, base: Path) -> None:
    frame = pd.read_csv(base / "gradient_shap_genomewide_scores.csv", low_memory=False)
    y = pd.to_numeric(frame["mean_abs_shap"], errors="raise").to_numpy(float)
    x, ticks, alternating = genome_coordinates(frame)
    palette = np.where(alternating == 0, "#315F8C", "#D8902F")
    ax.scatter(x, y, s=2.2, c=palette, alpha=0.72, linewidths=0, rasterized=True)
    top = np.argsort(-y, kind="stable")[:10]
    ax.scatter(x[top], y[top], s=31, facecolors="none", edgecolors="#A51C30", linewidths=1.0, zorder=4)
    # The top signals form three very tight linkage clusters.  Rank-specific
    # offsets keep every alias visible without implying independent loci.
    offsets = [
        (0, -23), (11, 18), (25, 38), (-12, 19), (25, -12),
        (-25, -22), (25, 8), (-18, 20), (-25, -43), (-25, -32),
    ]
    for rank, (index, offset) in enumerate(zip(top, offsets), start=1):
        alias = snp_alias(int(frame.iloc[index]["snp_index"]))
        ax.annotate(
            f"{rank}  {alias}", (x[index], y[index]), xytext=offset,
            textcoords="offset points", fontsize=6.6, color="#981B2B", weight="bold",
            ha="center" if offset[0] == 0 else ("left" if offset[0] > 0 else "right"),
            arrowprops={"arrowstyle": "-", "lw": 0.55, "color": "#A51C30"},
        )
    ax.scatter([], [], s=31, facecolors="none", edgecolors="#A51C30", linewidths=1.0, label="Top10 GradientSHAP SNP")
    ax.legend(loc="upper left", fontsize=6.8, frameon=False)
    ax.set_xticks([v for v, _ in ticks], [n for _, n in ticks], fontsize=7.3)
    ax.set_xlabel("Chromosome", fontsize=9)
    ax.set_ylabel("Material-balanced mean |GradientSHAP|", fontsize=9)
    ax.set_title("A  SNP first-order importance (genome-wide attribution)", loc="left", fontsize=11, weight="bold")
    ax.text(0.99, 0.98, "Attribution axis, not −log₁₀(p)", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.1, color="#4D5966")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)


def plot_b(ax: plt.Axes, base: Path, top_n: int = 15) -> list[str]:
    frame = pd.read_csv(base / "environment_gradient_shap_scores_v23.csv", low_memory=False)
    frame["material_mean_abs_shap"] = pd.to_numeric(frame["material_mean_abs_shap"], errors="raise")
    ranked = frame.sort_values("material_mean_abs_shap", ascending=False, kind="stable")
    shown = ranked.head(int(top_n)).iloc[::-1].copy()
    shown["category"] = shown["environment_factor"].map(factor_category)
    y = np.arange(len(shown))
    values = shown["material_mean_abs_shap"].to_numpy(float)
    colours = [FACTOR_COLOURS[name] for name in shown["category"]]
    for yi, value, colour in zip(y, values, colours):
        ax.hlines(yi, 0, value, color=colour, lw=1.5, alpha=0.88)
    ax.scatter(values, y, s=46, c=colours, edgecolors="#3A4650", linewidths=0.45, zorder=3)
    ax.set_yticks(y, [pretty_factor(v) for v in shown["environment_factor"]], fontsize=7.3)
    maximum = max(float(values.max()), 1e-30)
    for yi, value in zip(y, values):
        ax.text(value + maximum * 0.014, yi, f"{value:.3f}", va="center", fontsize=6.8, weight="bold")
    ax.set_xlim(0, maximum * 1.22)
    ax.set_xlabel("Material-balanced mean |GradientSHAP|", fontsize=9)
    ax.set_title(f"B  Environmental first-order importance (top {top_n})", loc="left", fontsize=11, weight="bold")
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=5,
               markerfacecolor=colour, markeredgecolor="#3A4650", label=name)
        for name, colour in FACTOR_COLOURS.items()
        if name in set(shown["category"])
    ]
    ax.legend(handles=handles, ncol=3, fontsize=6.1, loc="lower right", frameon=True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8)
    return ranked["environment_factor"].astype(str).tolist()


def plot_c(ax: plt.Axes, base: Path, branch: Path, factor_order: list[str]) -> None:
    heat = pd.read_csv(branch / "top50_screened_snp_IH_heatmap_signed.csv", low_memory=False)
    metadata = {"snp_index", "mean_abs_ih_across_primary_factors"}
    available = [name for name in heat.columns if name not in metadata]
    ordered = [name for name in factor_order if name in available]
    ordered += [name for name in available if name not in set(ordered)]
    matrix = heat[ordered].to_numpy(float)
    bound = float(np.nanquantile(np.abs(matrix), 0.995))
    if not np.isfinite(bound) or bound <= 0:
        bound = 1.0
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="RdBu_r",
                      norm=colors.TwoSlopeNorm(vcenter=0.0, vmin=-bound, vmax=bound))
    ax.set_yticks(np.arange(len(heat)), [snp_alias(v) for v in heat["snp_index"]], fontsize=5.2)
    ax.set_xticks(np.arange(len(ordered)), [pretty_factor(v) for v in ordered], rotation=90, fontsize=5.0)
    candidates = pd.read_csv(branch / "HSSI_candidates.csv", low_memory=False)
    row_lookup = {int(value): i for i, value in enumerate(heat["snp_index"])}
    col_lookup = {str(value): i for i, value in enumerate(ordered)}
    points = [
        (col_lookup[str(row.environment_factor)], row_lookup[int(row.snp_index)])
        for row in candidates.itertuples(index=False)
        if int(row.snp_index) in row_lookup and str(row.environment_factor) in col_lookup
    ]
    if points:
        xs, ys = zip(*points)
        ax.scatter(xs, ys, s=17, marker="o", facecolors="white",
                   edgecolors="#161B20", linewidths=0.55, alpha=1.0, zorder=4)
    ax.set_title("C  Second-order SNP×environment attribution", loc="left", fontsize=11, weight="bold")
    ax.set_xlabel("34 environmental factors ordered by panel-B importance", fontsize=8)
    ax.set_ylabel("Top 50 screened SNPs by mean |IH|", fontsize=8)
    colourbar = plt.colorbar(image, ax=ax, fraction=0.023, pad=0.010)
    colourbar.set_label("Material-balanced signed IH", fontsize=7.5)
    colourbar.ax.tick_params(labelsize=6.5)
    legend = Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                    markeredgecolor="#161B20", markersize=5.3,
                    label="Strict HSS: top1% + stability≥99/100 + empirical p<0.01")
    ax.legend(handles=[legend], loc="upper right", fontsize=6.2, frameon=True)


def stable_jitter(sample_index: np.ndarray, width: float) -> np.ndarray:
    values = np.asarray(sample_index, dtype=np.uint64)
    hashed = values * np.uint64(11400714819323198485) + np.uint64(3407)
    unit = (hashed % np.uint64(1_000_003)).astype(float) / 1_000_002.0
    return (unit - 0.5) * float(width)


def draw_gxe(ax: plt.Axes, data: pd.DataFrame, label: str, compact: bool = False) -> dict[str, Any]:
    data = data.loc[data["genotype_012"].isin([0, 1, 2])].copy()
    data["raw_value"] = pd.to_numeric(data["raw_value"], errors="raise")
    data["signed_ih"] = pd.to_numeric(data["signed_ih"], errors="raise")
    span = max(float(data["raw_value"].max() - data["raw_value"].min()), 1.0)
    offsets = {0: -0.005 * span, 1: 0.0, 2: 0.005 * span}
    counts: dict[int, int] = {}
    materials: dict[int, int] = {}
    coverage: dict[int, int] = {}
    for genotype in (2, 1, 0):
        group = data.loc[data["genotype_012"].eq(genotype)].copy()
        counts[genotype] = int(len(group))
        materials[genotype] = int(group["material_id"].astype(str).nunique())
        coverage[genotype] = int(group["raw_value"].nunique())
        if group.empty:
            continue
        x = group["raw_value"].to_numpy(float) + offsets[genotype]
        x += stable_jitter(group["sample_index"].to_numpy(np.int64), span * 0.009)
        ax.scatter(x, group["signed_ih"], s=8 if compact else 11,
                   color=GENOTYPE_COLOURS[genotype], alpha=0.18 if genotype != 1 else 0.28,
                   edgecolors="none", rasterized=True, zorder=2)
        medians = group.groupby("raw_value", as_index=False)["signed_ih"].median().sort_values("raw_value")
        if materials[genotype] >= 15 and len(medians) >= 2:
            mx = medians["raw_value"].to_numpy(float) + offsets[genotype]
            ax.plot(mx, medians["signed_ih"], color=GENOTYPE_COLOURS[genotype], lw=1.3, zorder=4)
            ax.scatter(mx, medians["signed_ih"], marker="D", s=22 if compact else 29,
                       color=GENOTYPE_COLOURS[genotype], edgecolors="white", linewidths=0.45, zorder=5)
    limit = max(float(np.nanmax(np.abs(data["signed_ih"]))) * 1.06, 1e-12)
    ax.set_ylim(-limit, limit)
    ax.axhline(0, color="#59636E", lw=0.8, linestyle="--", alpha=0.75)
    ax.grid(axis="y", color=GRID, lw=0.5, alpha=0.75)
    alias = str(data["snp_alias"].iloc[0])
    gene = str(data["gene_symbol"].iloc[0])
    factor = str(data["environment_factor"].iloc[0])
    title = f"{label}  {alias} × {pretty_factor(factor)}"
    ax.set_title("\n".join(textwrap.wrap(title, width=58)) + f"\n{gene}", loc="left",
                 fontsize=7.6 if compact else 9.0, weight="bold")
    ax.set_xlabel(f"{pretty_factor(factor)} (raw value)", fontsize=6.6 if compact else 7.7)
    ax.set_ylabel("Signed IH\n(128 real-genotype backgrounds)", fontsize=6.5 if compact else 7.7)
    stat = (
        f"strict HSS mean|IH|={float(data['selection_material_mean_abs_ih'].iloc[0]):.2e}; "
        f"stability={float(data['selection_bootstrap_frequency'].iloc[0]):.2f}; "
        f"p={float(data['selection_empirical_p'].iloc[0]):.4f}"
    )
    ax.text(0.01, 0.99, stat, transform=ax.transAxes, ha="left", va="top",
            fontsize=4.7 if compact else 5.9,
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#C2CAD2", "alpha": 0.90})
    ax.text(0.99, 0.02, "  ".join(f"G{g}: {counts.get(g,0)}/{materials.get(g,0)}" for g in (0,1,2)),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.6 if compact else 5.8,
            color="#3D4852", bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#D2D9DF", "alpha": 0.88})
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.0 if compact else 7.0)
    return {"snp_alias": alias, "gene_symbol": gene, "environment_factor": factor,
            "record_counts": counts, "material_counts": materials, "raw_value_counts": coverage}


def draw_first_order(ax: plt.Axes, data: pd.DataFrame, y_limit: float) -> dict[str, Any]:
    data = data.loc[data["genotype_012"].isin([0, 1, 2])].copy()
    counts: dict[int, int] = {}
    materials: dict[int, int] = {}
    groups = [g for g in (0, 1, 2) if data["genotype_012"].eq(g).any()]
    labels: list[str] = []
    for genotype in groups:
        group = data.loc[data["genotype_012"].eq(genotype)]
        counts[genotype] = int(len(group))
        materials[genotype] = int(group["material_id"].astype(str).nunique())
        jitter = stable_jitter(group["sample_index"].to_numpy(np.int64), 0.30)
        ax.scatter(genotype + jitter, group["signed_gradient_shap"], s=8,
                   color=GENOTYPE_COLOURS[genotype], alpha=0.20, edgecolors="none", rasterized=True)
        box = ax.boxplot([group["signed_gradient_shap"].to_numpy(float)], positions=[genotype], widths=0.42,
                         patch_artist=True, showfliers=False,
                         medianprops={"color":"#1B2630","lw":1.2},
                         whiskerprops={"color":"#42515D","lw":0.8},
                         capprops={"color":"#42515D","lw":0.8},
                         boxprops={"edgecolor":"#42515D","lw":0.8})
        box["boxes"][0].set_facecolor(GENOTYPE_COLOURS[genotype]); box["boxes"][0].set_alpha(0.20)
        labels.append(f"{genotype}\n{counts[genotype]} rec.\n{materials[genotype]} mat.")
    ax.set_xticks(groups, labels)
    ax.set_xlim(-0.55, 2.55); ax.set_ylim(-y_limit, y_limit)
    ax.axhline(0, color="#59636E", lw=0.8, linestyle="--", alpha=0.75)
    ax.grid(axis="y", color=GRID, lw=0.55, alpha=0.75)
    ax.set_xlabel("Genotype (allele-2 dosage)", fontsize=8)
    ax.set_ylabel("Record-level signed GradientSHAP", fontsize=8)
    first = data.iloc[0]
    ax.set_title(f"{first['snp_alias']}  |  SHAP rank {int(first['shap_rank'])}\nchr{int(first['chrom'])}:{int(first['pos']):,}",
                 loc="left", fontsize=9.5, weight="bold")
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7)
    return {"snp_alias": str(first["snp_alias"]), "record_counts": counts, "material_counts": materials}


def read_shards(out: Path, kind: str, expected_per_record: int) -> pd.DataFrame:
    directory = out / ("gradientshap_shards" if kind == "shap" else "ih_shards")
    pattern = "G2F_record_GradientSHAP_env_*_v38.csv.gz" if kind == "shap" else "G2F_background_IH_env_*_v38.csv.gz"
    paths = sorted(directory.glob(pattern))
    if len(paths) != EXPECTED_ENVIRONMENTS:
        raise ValueError(f"expected 24 {kind} shards, found {len(paths)}")
    frame = pd.concat([pd.read_csv(path, low_memory=False) for path in paths], ignore_index=True)
    if len(frame) != EXPECTED_RECORDS * expected_per_record:
        raise ValueError(f"{kind} merged row count changed: {len(frame)}")
    counts = frame.groupby(["snp_alias"] + ([] if kind == "shap" else ["environment_factor"])).size()
    if not counts.eq(EXPECTED_RECORDS).all():
        raise ValueError(f"{kind} does not contain one value per phenotype record and target")
    for column in ("background_sha256", "checkpoint_sha256"):
        if frame[column].astype(str).nunique() != 1:
            raise ValueError(f"{kind} {column} differs among shards")
    return frame


def attach_config(frame: pd.DataFrame, selection: pd.DataFrame, analysis: str) -> pd.DataFrame:
    config = selection.loc[selection["analysis"].eq(analysis)].set_index("snp_alias", verify_integrity=True)
    result = frame.copy()
    for column in config.columns:
        if column in {"analysis", "snp_index", "environment_factor", "environment_factor_index", "panel_order", "shap_rank"} and column in result:
            continue
        result[column] = result["snp_alias"].astype(str).map(config[column])
    result["panel_order"] = result["snp_alias"].astype(str).map(config["panel_order"]).astype(int)
    if analysis == "first_order_shap":
        result["shap_rank"] = result["snp_alias"].astype(str).map(config["shap_rank"]).astype(int)
    return result


def add_raw_environment(root: Path, frame: pd.DataFrame) -> pd.DataFrame:
    source = pd.read_csv(root / "data/g2f_ft_full/train_master.csv", low_memory=False)
    result = frame.copy()
    source["Env"] = source["Env"].astype(str)
    lookup: dict[tuple[str, str], float] = {}
    requested = result[["environment_id", "environment_factor"]].drop_duplicates()
    for row in requested.itertuples(index=False):
        subset = source.loc[source["Env"].eq(str(row.environment_id)), str(row.environment_factor)]
        unique = pd.to_numeric(subset, errors="coerce").dropna().unique()
        if len(unique) != 1:
            raise ValueError(f"raw value is not uniquely defined for {row.environment_id} × {row.environment_factor}")
        lookup[(str(row.environment_id), str(row.environment_factor))] = float(unique[0])
    result["raw_value"] = [
        lookup[(str(env), str(factor))]
        for env, factor in zip(result["environment_id"], result["environment_factor"])
    ]
    return result


def material_mean_abs(frame: pd.DataFrame, value: str) -> float:
    return float(frame.assign(_abs=np.abs(pd.to_numeric(frame[value], errors="raise")))
                 .groupby("material_id", sort=False)["_abs"].mean().mean())


def build_selection_table(records: pd.DataFrame, selection: pd.DataFrame, path: Path) -> None:
    rows: list[dict[str, Any]] = []
    config = selection.loc[selection["analysis"].eq("gxe_ih")].sort_values("panel_order")
    for cfg in config.itertuples(index=False):
        data = records.loc[records["snp_alias"].astype(str).eq(str(cfg.snp_alias))]
        row: dict[str, Any] = {
            "candidate_order": int(cfg.panel_order), "user_keep": "", "snp_alias": cfg.snp_alias,
            "snp_index_zero_based": int(cfg.snp_index), "chrom": int(cfg.chrom), "pos": int(cfg.pos),
            "gene_id": cfg.gene_id, "gene_symbol": cfg.gene_symbol, "function": cfg.function,
            "gene_relation": cfg.gene_relation, "distance_bp": cfg.distance_bp,
            "environment_factor": cfg.environment_factor,
            "strict_HSS_strength_rank": int(cfg.hss_strength_rank),
            "strict_HSS_material_mean_abs_IH": float(cfg.selection_material_mean_abs_ih),
            "strict_HSS_bootstrap_frequency": float(cfg.selection_bootstrap_frequency),
            "strict_HSS_empirical_p": float(cfg.selection_empirical_p),
            "background128_material_mean_abs_IH": material_mean_abs(data, "signed_ih"),
            "evidence_level": cfg.evidence_level, "evidence_ref": cfg.evidence_ref,
            "evidence_summary": cfg.evidence_summary, "selection_rule": cfg.selection_rule,
        }
        for genotype in (0, 1, 2):
            group = data.loc[data["genotype_012"].eq(genotype)]
            row[f"records_G{genotype}"] = int(len(group))
            row[f"materials_G{genotype}"] = int(group["material_id"].astype(str).nunique())
            row[f"raw_values_G{genotype}"] = int(group["raw_value"].nunique())
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def plot_first_order_gallery(records: pd.DataFrame, out: Path, dpi: int) -> list[dict[str, Any]]:
    values = pd.to_numeric(records["signed_gradient_shap"], errors="raise").to_numpy(float)
    limit = max(float(np.nanquantile(np.abs(values), 0.999)) * 1.15, 1e-12)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.7))
    audits = []
    for ax, order in zip(axes.flat, range(1, 5)):
        audits.append(draw_first_order(ax, records.loc[records["panel_order"].eq(order)], limit))
    fig.suptitle("Four strongest SNPs from the first-order GradientSHAP Top10", fontsize=14, weight="bold")
    fig.text(0.5, 0.012, "Points are phenotype records; boxes summarize observed genotype groups. Predictive attribution, not a causal effect.",
             ha="center", fontsize=8.5, color="#4D5966")
    fig.tight_layout(rect=(0.02, 0.045, 0.995, 0.95), h_pad=2.0, w_pad=1.6)
    save_all(fig, out / "Figure5E_G2F_FT_Top10_four_record_GradientSHAP_v38", dpi)
    plt.close(fig)
    return audits


def plot_gxe_gallery(records: pd.DataFrame, out: Path, dpi: int) -> list[dict[str, Any]]:
    fig, axes = plt.subplots(5, 2, figsize=(14, 20.8))
    audits = []
    for ax, order in zip(axes.flat, range(1, 11)):
        audits.append(draw_gxe(ax, records.loc[records["panel_order"].eq(order)], f"Candidate {order}"))
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=6,
                      markerfacecolor=GENOTYPE_COLOURS[g], markeredgecolor=GENOTYPE_COLOURS[g], label=f"Genotype {g}")
               for g in (0, 1, 2)]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Ten biologically interpretable strict-HSS SNP × environment candidates", fontsize=15, weight="bold")
    fig.text(0.5, 0.010, "Points are phenotype records; diamonds and lines are within-genotype medians across raw environmental values.",
             ha="center", fontsize=8.5, color="#4D5966")
    fig.tight_layout(rect=(0.025, 0.035, 0.995, 0.975), h_pad=2.1, w_pad=1.6)
    save_all(fig, out / "Figure5D_G2F_FT_10_GxE_candidates_background128_rawx_v38", dpi)
    plt.close(fig)
    return audits


def plot_composite(base: Path, branch: Path, records: pd.DataFrame, out: Path, dpi: int) -> None:
    fig = plt.figure(figsize=(24, 14), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[0.86, 1.45])
    plot_a(fig.add_subplot(grid[0, 0]), base)
    factor_order = plot_b(fig.add_subplot(grid[0, 1]), base, 15)
    plot_c(fig.add_subplot(grid[1, 0]), base, branch, factor_order)
    dgrid = grid[1, 1].subgridspec(2, 2, hspace=0.44, wspace=0.34)
    for order in range(1, 5):
        draw_gxe(fig.add_subplot(dgrid[(order - 1) // 2, (order - 1) % 2]),
                 records.loc[records["panel_order"].eq(order)], f"D{order}", compact=True)
    fig.suptitle("Maize G2F — FT: first-order importance and strict screened SNP×environment HSS interpretation",
                 fontsize=15, weight="bold")
    save_all(fig, out / "Figure5_G2F_FT_teacher_ABCD_explainable_background128_v38", dpi)
    plt.close(fig)


def plot_static(root: Path, fixture: Path | None, out: Path, dpi: int) -> None:
    base, branch = static_paths(root, fixture)
    fig, axes = plt.subplots(3, 1, figsize=(16, 17), gridspec_kw={"height_ratios":[0.75,0.85,1.75]})
    plot_a(axes[0], base)
    order = plot_b(axes[1], base, 15)
    plot_c(axes[2], base, branch, order)
    fig.tight_layout(h_pad=2.0)
    save_all(fig, out / "G2F_Fig5_ABC_static_precompute_v38", dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fixture-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    root = args.root.resolve()
    fixture = args.fixture_dir.resolve() if args.fixture_dir else None
    out = (args.output_dir or output_dir(root)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.static_only:
        plot_static(root, fixture, out, int(args.dpi))
        print(json.dumps({"revision": REVISION, "status": "PASS", "static_only": True, "output_dir": str(out)}, indent=2))
        return
    selection = load_selection(root)
    validate_gxe_against_hss(root, selection)
    first = attach_config(read_shards(out, "shap", 4), selection, "first_order_shap")
    gxe = attach_config(read_shards(out, "ih", 10), selection, "gxe_ih")
    gxe = add_raw_environment(root, gxe)
    first = first.sort_values(["panel_order", "sample_index"], kind="stable")
    gxe = gxe.sort_values(["panel_order", "sample_index"], kind="stable")
    first_path = out / "G2F_Fig5E_Top10_four_record_GradientSHAP_v38.csv.gz"
    gxe_path = out / "G2F_Fig5D_10_GxE_record_values_background128_v38.csv.gz"
    first.to_csv(first_path, index=False, compression={"method":"gzip","compresslevel":6,"mtime":0})
    gxe.to_csv(gxe_path, index=False, compression={"method":"gzip","compresslevel":6,"mtime":0})
    build_selection_table(gxe, selection, out / "G2F_Fig5D_10_candidate_selection_v38.csv")
    first_audit = plot_first_order_gallery(first, out, int(args.dpi))
    gxe_audit = plot_gxe_gallery(gxe, out, int(args.dpi))
    plot_composite(base_dir(root), hss_dir(root), gxe, out, int(args.dpi))
    payload = {
        "revision": REVISION, "status": "PASS", "training_performed": False,
        "HSS_rerun": False, "bootstrap_rerun": False, "permutation_rerun": False,
        "source_HSS_analysis": ANALYSIS,
        "claim_scope": "conditional on the pre-locked genome-wide first-order top-1% SNP screen",
        "background": "mean attribution over 128 deterministic representative real-material genotypes; seed 3407",
        "environment_x": "raw source value used for display; model calculations used the locked standardized vectors",
        "first_order": {"n_snps": 4, "records_per_snp": EXPECTED_RECORDS, "panels": first_audit},
        "second_order": {"n_pairs": 10, "records_per_pair": EXPECTED_RECORDS, "panels": gxe_audit},
        "outputs": {
            "main": str(out / "Figure5_G2F_FT_teacher_ABCD_explainable_background128_v38.png"),
            "gxe_gallery": str(out / "Figure5D_G2F_FT_10_GxE_candidates_background128_rawx_v38.png"),
            "first_order_gallery": str(out / "Figure5E_G2F_FT_Top10_four_record_GradientSHAP_v38.png"),
            "candidate_selection": str(out / "G2F_Fig5D_10_candidate_selection_v38.csv"),
        },
    }
    write_json(out / "G2F_Fig5_v38_audit.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
