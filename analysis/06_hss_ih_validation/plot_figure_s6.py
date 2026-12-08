#!/usr/bin/env python3
"""Generate final publication Figure S6 (Panels A + B + C) using 10, 15, and 20 environments
(3,690 factorial-grid runs + 20 end-to-end GEPNet GPU retrainings).
Regular (non-bold) typography, no gray legend boxes, cohesive Nature-style palette.
"""
from __future__ import annotations

import collections
import csv
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "results"
THREE_STAGE_CSV = DATA_DIR / "grid_e10_e20_standard_metrics.csv"
CORR_CSV = DATA_DIR / "grid_e10_e20_correlated_metrics.csv"
ENV15_CSV = DATA_DIR / "grid_e15_metrics.csv"
PANEL_C_CSV = DATA_DIR / "end_to_end_replicate_metrics.csv"

KEEP_ENVS = {10, 15, 20}


def load_data():
    lin_by_cell = collections.defaultdict(list)
    mech_summary = collections.defaultdict(lambda: collections.defaultdict(list))
    corr_by_rho = collections.defaultdict(lambda: collections.defaultdict(list))

    # Load E=10 and E=20 from three_stage_replicate_metrics.csv
    with THREE_STAGE_CSV.open() as f:
        for row in csv.DictReader(f):
            mech, stage = row["mechanism"], row["stage"]
            e = int(float(row["n_environments"]))
            if e not in KEEP_ENVS or mech not in ("linear", "quadratic", "null") or stage != "3_maximum_null":
                continue
            if mech == "null":
                mech_summary["null"]["fpr"].append(float(row["null_any_selection"]))
            else:
                pwr, fdr = float(row["pair_recovery"]), float(row["macro_fdr"])
                mech_summary[mech]["power"].append(pwr)
                mech_summary[mech]["fdr"].append(fdr)
                if mech == "linear":
                    cell = (e, round(float(row["h2"]), 2), round(float(row["effect"]), 2))
                    lin_by_cell[cell].append((pwr, fdr))

    # Load E=10 and E=20 correlated runs from full_out_2160
    with CORR_CSV.open() as source:
        for row in csv.DictReader(source):
            rho = round(float(row["rho"]), 1)
            corr_by_rho[rho]["fdr"].append(float(row["s3_fdr"]))
            corr_by_rho[rho]["power"].append(float(row["s3_power"]))
            corr_by_rho[rho]["decoy"].append(float(row["s3_decoy"]))

    # Load E=15 runs from env15_results.csv
    with ENV15_CSV.open() as f:
        for row in csv.DictReader(f):
            mech = row["mechanism"]
            if mech == "null":
                mech_summary["null"]["fpr"].append(float(row["null_any_selection"]))
            elif mech in ("linear", "quadratic"):
                pwr, fdr = float(row["power"]), float(row["macro_fdr"])
                mech_summary[mech]["power"].append(pwr)
                mech_summary[mech]["fdr"].append(fdr)
                if mech == "linear":
                    cell = (15, round(float(row["h2"]), 2), round(float(row["effect"]), 2))
                    lin_by_cell[cell].append((pwr, fdr))
            elif mech == "correlated_paired":
                rho = round(float(row["rho"]), 1)
                corr_by_rho[rho]["fdr"].append(float(row["macro_fdr"]))
                corr_by_rho[rho]["power"].append(float(row["power"]))
                corr_by_rho[rho]["decoy"].append(float(row["decoy_rate"]))

    panel_c = collections.defaultdict(lambda: collections.defaultdict(list))
    with PANEL_C_CSV.open() as f:
        for row in csv.DictReader(f):
            sc = row["scenario"]
            panel_c[sc]["pcc"].append(float(row["val_macro_pcc"]))
            panel_c[sc]["sel"].append(float(row["n_selected"]))
            if sc == "null":
                panel_c[sc]["fpr"].append(float(row["null_any_selection"]))
            else:
                panel_c[sc]["power"].append(float(row["pair_recovery"]))
                panel_c[sc]["fdr"].append(float(row["macro_fdr"]))
                if sc == "correlated":
                    panel_c[sc]["decoy"].append(float(row["decoy_rate"]))

    return lin_by_cell, mech_summary, corr_by_rho, panel_c


def mean_se(vals):
    arr = np.asarray(vals, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    lin_by_cell, mech_summary, corr_by_rho, panel_c = load_data()

    # Print verified summary counts & stats
    n_lin = len(mech_summary["linear"]["fdr"])
    n_quad = len(mech_summary["quadratic"]["fdr"])
    n_null = len(mech_summary["null"]["fpr"])
    n_corr = sum(len(corr_by_rho[r]["fdr"]) for r in (0.0, 0.3, 0.7, 0.9))
    print(f"Verified counts: linear={n_lin}, quadratic={n_quad}, corr={n_corr}, null={n_null}, TOTAL={n_lin+n_quad+n_corr+n_null}")
    print(f"Linear    : Power={mean_se(mech_summary['linear']['power'])[0]*100:.2f}%, FDR={mean_se(mech_summary['linear']['fdr'])[0]*100:.2f}%")
    print(f"Quadratic : Power={mean_se(mech_summary['quadratic']['power'])[0]*100:.2f}%, FDR={mean_se(mech_summary['quadratic']['fdr'])[0]*100:.2f}%")
    print(f"Null      : FPR={mean_se(mech_summary['null']['fpr'])[0]*100:.2f}% ({int(sum(mech_summary['null']['fpr']))}/{n_null})")
    all_corr_p, all_corr_f, all_corr_d = [], [], []
    for r in (0.0, 0.3, 0.7, 0.9):
        all_corr_p.extend(corr_by_rho[r]["power"])
        all_corr_f.extend(corr_by_rho[r]["fdr"])
        all_corr_d.extend(corr_by_rho[r]["decoy"])
        print(f"Corr rho={r:.1f}: Power={mean_se(corr_by_rho[r]['power'])[0]*100:.2f}%, "
              f"FDR={mean_se(corr_by_rho[r]['fdr'])[0]*100:.2f}%, Decoy={mean_se(corr_by_rho[r]['decoy'])[0]*100:.2f}%")
    print(f"Corr ALL  : Power={np.mean(all_corr_p)*100:.2f}%, FDR={np.mean(all_corr_f)*100:.2f}%, Decoy={np.mean(all_corr_d)*100:.2f}%")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "axes.titleweight": "normal",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "axes.labelsize": 14.0,
    })

    C_BLUE = "#3B75AF"
    C_TEAL = "#2A9D8F"
    C_CORAL = "#D95F59"
    C_AMBER = "#E69F00"
    C_SLATE = "#7A8B99"
    C_PURPLE = "#6C63AC"

    fig = plt.figure(figsize=(15.0, 14.4), dpi=300)
    outer = gridspec.GridSpec(3, 1, height_ratios=[1.12, 0.95, 0.95], hspace=0.36, figure=fig)

    # ===================== PANEL A: Linear Power & Macro FDR (10, 15, 20 envs) =====================
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[0], hspace=0.22, wspace=0.16)
    envs, h2s, effs = (10, 15, 20), (0.3, 0.5, 0.7), (0.1, 0.3, 0.5)
    h2_colors = {0.3: C_BLUE, 0.5: C_AMBER, 0.7: C_CORAL}

    for col_idx, e in enumerate(envs):
        ax_p = fig.add_subplot(gs_a[0, col_idx])
        ax_f = fig.add_subplot(gs_a[1, col_idx])
        for h2 in h2s:
            c = h2_colors[h2]
            p_m, p_se, f_m, f_se = [], [], [], []
            for b in effs:
                vals = lin_by_cell[(e, h2, b)]
                pm, pse = mean_se([x[0] for x in vals])
                fm, fse = mean_se([x[1] for x in vals])
                p_m.append(pm); p_se.append(pse)
                f_m.append(fm); f_se.append(fse)
            ax_p.errorbar(effs, p_m, yerr=p_se, color=c, marker="o", lw=2.2, ms=6.2, capsize=3.2, label=f"$h^2$ = {h2:.1f}")
            ax_f.errorbar(effs, f_m, yerr=f_se, color=c, marker="s", lw=2.2, ms=5.8, capsize=3.2)

        ax_p.set_title(f"{e} environments", fontsize=14.0, pad=7)
        ax_p.set_ylim(0.0, 1.06)
        ax_p.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_p.set_xticks(effs); ax_p.set_xticklabels([])
        ax_p.grid(alpha=0.20, lw=0.6)
        if col_idx == 0:
            ax_p.set_ylabel("Power", fontsize=14.0)
        if col_idx == 2:
            ax_p.legend(loc="lower right", fontsize=12.0, frameon=False)

        ax_f.set_ylim(-0.02, 1.06)
        ax_f.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_f.set_xticks(effs); ax_f.set_xticklabels([f"{b:.1f}" for b in effs], fontsize=12.5)
        ax_f.set_xlabel("Interaction effect size", fontsize=13.5)
        ax_f.grid(alpha=0.20, lw=0.6)
        if col_idx == 0:
            ax_f.set_ylabel("Macro FDR", fontsize=14.0)

    fig.text(0.052, 0.908, "A", fontsize=20)

    # ===================== PANEL B: Macro FDR / Null FPR (left) & Power (right) =====================
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.18, 1.0], wspace=0.22)

    ax_b1 = fig.add_subplot(gs_b[0, 0])
    labels_b1 = ["Linear", "Quadratic", "ρ = 0.0", "ρ = 0.3", "ρ = 0.7", "ρ = 0.9", "Null"]
    fdr_m, fdr_se = [], []
    for vals in (mech_summary["linear"]["fdr"], mech_summary["quadratic"]["fdr"],
                 corr_by_rho[0.0]["fdr"], corr_by_rho[0.3]["fdr"], corr_by_rho[0.7]["fdr"], corr_by_rho[0.9]["fdr"],
                 mech_summary["null"]["fpr"]):
        m, se = mean_se(vals); fdr_m.append(m * 100); fdr_se.append(se * 100)

    from matplotlib.patches import Patch
    x = np.arange(len(labels_b1))
    # Distinct muted palette for Panel B left (zero color reuse with Panels A, B-right, or C)
    C_OLIVE = "#739E63"
    C_TERRA = "#C98253"
    C_MAUVE = "#B06A8A"
    b_colors = [C_OLIVE, C_TERRA, C_MAUVE, C_MAUVE, C_MAUVE, C_MAUVE, C_SLATE]
    b_edges = ["#4B6E3E", "#8F5632", "#7A425C", "#7A425C", "#7A425C", "#7A425C", "#4E5D6C"]
    bars = ax_b1.bar(x, fdr_m, yerr=fdr_se, width=0.56, color=b_colors, alpha=0.88,
                     edgecolor=b_edges, lw=0.8, capsize=3.5, error_kw={"elinewidth": 1.1})
    for bar, se in zip(bars, fdr_se):
        h = bar.get_height()
        fmt = f"{h:.2f}%" if h < 2 else f"{h:.1f}%"
        ax_b1.text(bar.get_x() + bar.get_width() / 2, h + se + 0.35, fmt, ha="center", va="bottom",
                   fontsize=11.5, color="#243B53")
    b1_handles = [
        Patch(facecolor=C_OLIVE, edgecolor="#4B6E3E", alpha=0.88, label="Linear (Macro FDR)"),
        Patch(facecolor=C_TERRA, edgecolor="#8F5632", alpha=0.88, label="Quadratic (Macro FDR)"),
        Patch(facecolor=C_MAUVE, edgecolor="#7A425C", alpha=0.88, label="Correlated env. (Macro FDR)"),
        Patch(facecolor=C_SLATE, edgecolor="#4E5D6C", alpha=0.88, label="Null (Experiment-wise FPR)"),
    ]
    ax_b1.legend(handles=b1_handles, loc="upper left", ncol=2, fontsize=10.8, frameon=False,
                 columnspacing=1.2, handletextpad=0.5)
    ax_b1.set_xticks(x); ax_b1.set_xticklabels(labels_b1, fontsize=12.0)
    ax_b1.set_ylim(0, 14.8)
    ax_b1.set_ylabel("Macro FDR / Null FPR (%)", fontsize=14.0)
    ax_b1.grid(axis="y", alpha=0.20, lw=0.6)

    ax_b2 = fig.add_subplot(gs_b[0, 1])
    labels_b2 = ["Linear", "Quadratic", "ρ = 0.0", "ρ = 0.3", "ρ = 0.7", "ρ = 0.9"]
    pwr_m, pwr_se = [], []
    for vals in (mech_summary["linear"]["power"], mech_summary["quadratic"]["power"],
                 corr_by_rho[0.0]["power"], corr_by_rho[0.3]["power"], corr_by_rho[0.7]["power"], corr_by_rho[0.9]["power"]):
        m, se = mean_se(vals); pwr_m.append(m * 100); pwr_se.append(se * 100)
    dec_m = [mean_se(corr_by_rho[r]["decoy"])[0] * 100 for r in (0.0, 0.3, 0.7, 0.9)]
    x2 = np.arange(len(labels_b2))
    bars_p = ax_b2.bar(x2, pwr_m, yerr=pwr_se, width=0.52, color=C_TEAL, alpha=0.86,
                       edgecolor="#1E6F64", lw=0.8, capsize=3.5, error_kw={"elinewidth": 1.1},
                       label="Power (exact pair recovery)")
    for bar, se in zip(bars_p, pwr_se):
        h = bar.get_height()
        ax_b2.text(bar.get_x() + bar.get_width() / 2, h + se + 1.8, f"{h:.1f}%", ha="center", va="bottom",
                   fontsize=11.5, color="#1D4E47")
    corr_x = x2[2:]
    ax_b2.plot(corr_x, dec_m, color=C_CORAL, ls="-", marker="o", ms=6.2, lw=2.0, label="Decoy misattribution")
    for xi, yi in zip(corr_x, dec_m):
        ax_b2.text(xi, yi + 4.2, f"{yi:.2f}%", ha="center", va="bottom", fontsize=10.8,
                   color="#A63A35", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
    ax_b2.set_xticks(x2); ax_b2.set_xticklabels(labels_b2, fontsize=12.0)
    ax_b2.set_ylim(0, 132)
    ax_b2.set_ylabel("Power / Decoy rate (%)", fontsize=14.0)
    ax_b2.legend(loc="upper center", ncol=1, fontsize=11.5, frameon=False)
    ax_b2.grid(axis="y", alpha=0.20, lw=0.6)

    fig.text(0.052, 0.598, "B", fontsize=20)

    # ===================== PANEL C: End-to-End GEPNet Retraining =====================
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[1.18, 1.0], wspace=0.22)

    ax_c1 = fig.add_subplot(gs_c[0, 0])
    sc_order = ["linear", "quadratic", "correlated", "null"]
    sc_labels = ["Linear", "Quadratic", "Correlated\n(ρ = 0.7)", "Null"]
    xc = np.arange(len(sc_order))
    w = 0.34

    pwr_c = [mean_se(panel_c[s]["power"])[0] * 100 for s in sc_order[:3]]
    pwr_c_se = [mean_se(panel_c[s]["power"])[1] * 100 for s in sc_order[:3]]
    fdr_c = [mean_se(panel_c[s]["fdr"])[0] * 100 for s in sc_order[:3]] + [mean_se(panel_c["null"]["fpr"])[0] * 100]
    fdr_c_se = [mean_se(panel_c[s]["fdr"])[1] * 100 for s in sc_order[:3]] + [mean_se(panel_c["null"]["fpr"])[1] * 100]

    bc1 = ax_c1.bar(xc[:3] - w / 2, pwr_c, yerr=pwr_c_se, width=w, color=C_TEAL, alpha=0.86,
                    edgecolor="#1E6F64", lw=0.8, capsize=3.5, label="Power")
    bc2 = ax_c1.bar(xc + np.array([w / 2, w / 2, w / 2, 0.0]), fdr_c, yerr=fdr_c_se, width=w, color=C_BLUE, alpha=0.88,
                    edgecolor="#244B73", lw=0.8, capsize=3.5, label="Macro FDR / Null FPR")

    rng_jit = np.random.default_rng(42)
    for i, s in enumerate(sc_order[:3]):
        pts_p = np.asarray(panel_c[s]["power"]) * 100
        pts_f = np.asarray(panel_c[s]["fdr"]) * 100
        ax_c1.scatter(np.full_like(pts_p, xc[i] - w / 2) + rng_jit.uniform(-0.06, 0.06, len(pts_p)),
                      pts_p, color="#165048", s=24, alpha=0.8, zorder=4)
        ax_c1.scatter(np.full_like(pts_f, xc[i] + w / 2) + rng_jit.uniform(-0.06, 0.06, len(pts_f)),
                      pts_f, color="#1A3A5C", s=24, alpha=0.8, zorder=4)
    ax_c1.scatter(np.full(5, xc[3]) + rng_jit.uniform(-0.06, 0.06, 5), np.zeros(5),
                  color="#1A3A5C", s=26, alpha=0.85, zorder=4)

    for i, (bar, se) in enumerate(zip(bc1, pwr_c_se)):
        h = bar.get_height()
        top_y = max(h + se, max(panel_c[sc_order[i]]["power"]) * 100) + 3.5
        ax_c1.text(bar.get_x() + bar.get_width() / 2, top_y, f"{h:.1f}%", ha="center", va="bottom",
                   fontsize=11.5, color="#1D4E47")
    for idx_b, (bar, se) in enumerate(zip(bc2, fdr_c_se)):
        h = bar.get_height()
        lbl = "0.0%" if idx_b == 3 else f"{h:.1f}%"
        top_y = (h + se + 3.5) if idx_b == 3 else (max(h + se, max(panel_c[sc_order[idx_b]]["fdr"]) * 100) + 3.0)
        ax_c1.text(bar.get_x() + bar.get_width() / 2, top_y, lbl, ha="center", va="bottom",
                   fontsize=11.5, color="#243B53")

    ax_c1.set_xticks(xc); ax_c1.set_xticklabels(sc_labels, fontsize=12.0)
    ax_c1.set_ylim(0, 130)
    ax_c1.set_ylabel("Power / Macro FDR (%)", fontsize=14.0)
    ax_c1.legend(loc="upper right", ncol=2, fontsize=11.5, frameon=False)
    ax_c1.grid(axis="y", alpha=0.20, lw=0.6)

    ax_c2 = fig.add_subplot(gs_c[0, 1])
    pcc_m = [mean_se(panel_c[s]["pcc"])[0] for s in sc_order]
    pcc_se = [mean_se(panel_c[s]["pcc"])[1] for s in sc_order]
    sel_m = [mean_se(panel_c[s]["sel"])[0] for s in sc_order]
    sel_se = [mean_se(panel_c[s]["sel"])[1] for s in sc_order]

    ax_c2_r = ax_c2.twinx()
    ax_c2_r.spines["top"].set_visible(False)
    ax_c2_r.tick_params(axis="y", labelsize=12.5)

    b_sel = ax_c2.bar(xc - 0.19, sel_m, yerr=sel_se, width=0.35, color=C_PURPLE, alpha=0.82,
                      edgecolor="#4A4280", lw=0.8, capsize=3.5, label="Selected pairs")
    b_pcc = ax_c2_r.bar(xc + 0.19, pcc_m, yerr=pcc_se, width=0.35, color=C_AMBER, alpha=0.84,
                        edgecolor="#B37B00", lw=0.8, capsize=3.5, label="Validation Macro-PCC")

    for bar, se in zip(b_sel, sel_se):
        h = bar.get_height()
        ax_c2.text(bar.get_x() + bar.get_width() / 2, h + se + 0.4, f"{h:.1f}", ha="center", va="bottom",
                   fontsize=11.5, color="#4A4280")
    for bar, se in zip(b_pcc, pcc_se):
        h = bar.get_height()
        ax_c2_r.text(bar.get_x() + bar.get_width() / 2, h + se + 0.03, f"{h:.2f}", ha="center", va="bottom",
                     fontsize=11.5, color="#996900")

    ax_c2.set_xticks(xc); ax_c2.set_xticklabels(["Linear", "Quadratic", "Correlated\n(ρ = 0.7)", "Null"], fontsize=12.0)
    ax_c2.set_ylim(0, 15.8)
    ax_c2_r.set_ylim(0, 1.15)
    ax_c2.set_ylabel("Selected pairs (count)", fontsize=14.0, color="#4A4280")
    ax_c2_r.set_ylabel("Validation Macro-PCC", fontsize=14.0, color="#996900")
    ax_c2.grid(axis="y", alpha=0.20, lw=0.6)

    h1, l1 = ax_c2.get_legend_handles_labels()
    h2, l2 = ax_c2_r.get_legend_handles_labels()
    ax_c2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=1, fontsize=11.5, frameon=False)
    fig.text(0.052, 0.318, "C", fontsize=20)

    out_png = output_dir / "Figure_HSS_IH_Simulation_ABC.png"
    out_pdf = output_dir / "Figure_HSS_IH_Simulation_ABC.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved final S6 (E=10,15,20): {out_png}")


if __name__ == "__main__":
    main()
