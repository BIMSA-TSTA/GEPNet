#!/usr/bin/env python3
"""Build train-only SNP priors for V15-Dosage.

This is a pure-Python EMMAX-style implementation for the FIP task contract.
It never reads validation/test phenotypes for weight estimation. For each
task, the script estimates a kinship-whitened null model on train records,
then tests:

* g_weight: SNP main effect after environment and PC covariates.
* gxe_weight: joint SNP x environment interaction after the main SNP effect.

The output weights are non-negative SNP-level vectors aligned to the genotype
matrix columns and are intended to be passed to fip_training_common via
--g-weight-npy and --gxe-weight-npy.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg, stats

HERE = Path(__file__).resolve().parent
PREPARATION_DIR = HERE.parent
for candidate in (HERE, PREPARATION_DIR):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import wheat_nucleotide_baseline_common as common


def parser_for() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build train-only EMMAX-style G and GxE SNP weights for one FIP task",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    common.add_task_arguments(parser)
    parser.add_argument("--dosage-npz", type=Path, default=common.DEFAULT_DOSAGE_NPZ)
    parser.add_argument("--snp-index-csv", type=Path, default=common.DEFAULT_SNP_INDEX)
    parser.add_argument("--environment-csv", type=Path, default=common.DEFAULT_ENVIRONMENT_CSV)
    parser.add_argument(
        "--environment-schema-json",
        type=Path,
        default=common.DEFAULT_ENVIRONMENT_SCHEMA,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-pcs", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--ridge", type=float, default=1e-8)
    parser.add_argument("--delta-min-log10", type=float, default=-3.0)
    parser.add_argument("--delta-max-log10", type=float, default=3.0)
    parser.add_argument("--delta-grid-size", type=int, default=41)
    parser.add_argument("--weight-percentile-scale", type=float, default=95.0)
    parser.add_argument("--weight-raw-clip", type=float, default=12.0)
    parser.add_argument("--interaction-whitening", choices=("joint", "separate"), default="joint",
                        help="Joint GLS follows equations 8–9. Separate whitening reproduces the archived FIP weighting implementation.")
    parser.add_argument("--allow-unavailable", action="store_true")
    return parser


def one_hot_drop_first(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    labels = sorted(values.astype(str).unique().tolist())
    if len(labels) <= 1:
        return np.zeros((len(values), 0), dtype=np.float64), []
    columns = labels[1:]
    mapping = {label: index for index, label in enumerate(columns)}
    out = np.zeros((len(values), len(columns)), dtype=np.float64)
    for row, value in enumerate(values.astype(str)):
        col = mapping.get(value)
        if col is not None:
            out[row, col] = 1.0
    return out, columns


def centered_scaled(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, ddof=0, keepdims=True)
    std[~np.isfinite(std) | (std <= 1e-12)] = 1.0
    return (values - mean) / std


def record_pcs(
    genotype_by_material: np.ndarray,
    unique_rows: np.ndarray,
    record_rows: np.ndarray,
    n_pcs: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if n_pcs <= 0:
        return np.zeros((len(record_rows), 0), dtype=np.float64), {"n_pcs": 0}
    unique_x = centered_scaled(genotype_by_material[unique_rows])
    unique_x = np.nan_to_num(unique_x, nan=0.0, posinf=0.0, neginf=0.0)
    u, singular, _ = np.linalg.svd(unique_x, full_matrices=False)
    keep = int(min(n_pcs, u.shape[1]))
    material_scores = u[:, :keep] * singular[:keep][None, :]
    row_to_index = {int(row): index for index, row in enumerate(unique_rows)}
    scores = np.vstack([material_scores[row_to_index[int(row)]] for row in record_rows])
    scores = centered_scaled(scores)
    return scores, {
        "n_pcs_requested": int(n_pcs),
        "n_pcs_used": keep,
        "singular_values": singular[:keep].tolist(),
        "fit_scope": "unique train material genotype rows only",
    }


def kinship_from_records(x: np.ndarray, ridge: float) -> np.ndarray:
    x = centered_scaled(x)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    denom = max(1, x.shape[1])
    k = (x @ x.T) / float(denom)
    k = (k + k.T) / 2.0
    k.flat[:: k.shape[0] + 1] += float(ridge)
    return k


def whiten_with_eigendecomposition(
    matrix: np.ndarray, eigvecs: np.ndarray, eigvals: np.ndarray, delta: float
) -> np.ndarray:
    scale = 1.0 / np.sqrt(np.maximum(eigvals + delta, 1e-12))
    return eigvecs @ (scale[:, None] * (eigvecs.T @ matrix))


def estimate_delta(
    y: np.ndarray,
    covariates: np.ndarray,
    eigvecs: np.ndarray,
    eigvals: np.ndarray,
    log10_min: float,
    log10_max: float,
    grid_size: int,
) -> tuple[float, pd.DataFrame]:
    y2 = y.reshape(-1, 1)
    candidates = np.logspace(log10_min, log10_max, int(grid_size))
    rows: list[dict[str, float]] = []
    best_delta, best_nll = float(candidates[0]), math.inf
    for delta in candidates:
        yw = whiten_with_eigendecomposition(y2, eigvecs, eigvals, float(delta)).ravel()
        cw = whiten_with_eigendecomposition(covariates, eigvecs, eigvals, float(delta))
        beta, *_ = np.linalg.lstsq(cw, yw, rcond=None)
        residual = yw - cw @ beta
        rss = max(float(residual @ residual), 1e-12)
        n = len(yw)
        nll = float(np.log(np.maximum(eigvals + delta, 1e-12)).sum() + n * np.log(rss / n))
        rows.append({"delta": float(delta), "null_nll": nll, "rss": rss})
        if nll < best_nll:
            best_nll, best_delta = nll, float(delta)
    return best_delta, pd.DataFrame(rows)


def residualize_against_q(q: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if q.size == 0:
        return matrix
    return matrix - q @ (q.T @ matrix)


def p_to_weight(p_values: np.ndarray, percentile: float, raw_clip: float) -> tuple[np.ndarray, dict[str, Any]]:
    p = np.asarray(p_values, dtype=np.float64)
    p = np.where(np.isfinite(p), p, 1.0)
    p = np.clip(p, 1e-300, 1.0)
    raw = -np.log10(p)
    raw = np.clip(raw, 0.0, float(raw_clip))
    positive = raw[raw > 0]
    if len(positive):
        scale = float(np.percentile(positive, percentile))
        if not math.isfinite(scale) or scale <= 1e-12:
            scale = 1.0
    else:
        scale = 1.0
    weights = (1.0 + raw / scale).astype(np.float32)
    return weights, {
        "transform": "1 + clipped(-log10(p)) / train_positive_percentile",
        "raw_clip": float(raw_clip),
        "positive_percentile": float(percentile),
        "scale": scale,
        "raw_min": float(raw.min()),
        "raw_max": float(raw.max()),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "weight_mean": float(weights.mean()),
    }


def main_effect_pvalues(
    xw: np.ndarray,
    yw: np.ndarray,
    q_base: np.ndarray,
    rss_base: float,
    rank_base: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_res = residualize_against_q(q_base, xw)
    y_res = residualize_against_q(q_base, yw.reshape(-1, 1)).ravel()
    xx = np.sum(x_res * x_res, axis=0)
    xy = y_res @ x_res
    valid = xx > 1e-12
    delta_rss = np.zeros(xw.shape[1], dtype=np.float64)
    delta_rss[valid] = (xy[valid] * xy[valid]) / xx[valid]
    rss_full = np.maximum(rss_base - delta_rss, 1e-12)
    df2 = max(1, len(yw) - rank_base - 1)
    f_stat = np.zeros(xw.shape[1], dtype=np.float64)
    f_stat[valid] = delta_rss[valid] / (rss_full[valid] / df2)
    p = np.ones(xw.shape[1], dtype=np.float64)
    p[valid] = stats.f.sf(f_stat[valid], 1, df2)
    return p, rss_full, valid


def interaction_pvalues(
    xw: np.ndarray,
    yw: np.ndarray,
    env_w: np.ndarray,
    q_base: np.ndarray,
    rank_base: int,
    main_rss: np.ndarray,
    main_valid: np.ndarray,
) -> np.ndarray:
    n_snps = xw.shape[1]
    n_env_terms = env_w.shape[1]
    if n_env_terms == 0:
        return np.ones(n_snps, dtype=np.float64)
    p = np.ones(n_snps, dtype=np.float64)
    for index in range(n_snps):
        if not main_valid[index]:
            continue
        x_col = xw[:, [index]]
        reduced = np.column_stack([q_base, residualize_against_q(q_base, x_col)])
        q_reduced, _ = np.linalg.qr(reduced, mode="reduced")
        interaction = env_w * x_col
        interaction_res = residualize_against_q(q_reduced, interaction)
        if np.linalg.matrix_rank(interaction_res, tol=1e-10) == 0:
            continue
        full = np.column_stack([q_reduced, interaction_res])
        q_full, _ = np.linalg.qr(full, mode="reduced")
        y_full_res = residualize_against_q(q_full, yw.reshape(-1, 1)).ravel()
        rss_full = max(float(y_full_res @ y_full_res), 1e-12)
        df1 = max(1, int(q_full.shape[1] - q_reduced.shape[1]))
        df2 = max(1, len(yw) - int(q_full.shape[1]))
        numerator = max(float(main_rss[index] - rss_full), 0.0) / df1
        denominator = rss_full / df2
        p[index] = stats.f.sf(numerator / denominator, df1, df2) if denominator > 0 else 1.0
    return p


def joint_interaction_pvalues(
    x_raw: np.ndarray,
    xw: np.ndarray,
    yw: np.ndarray,
    environments: np.ndarray,
    q_base: np.ndarray,
    main_rss: np.ndarray,
    main_valid: np.ndarray,
    eigvecs: np.ndarray,
    eigvals: np.ndarray,
    delta: float,
) -> np.ndarray:
    """Test W diag(x) D jointly after conditioning on the whitened SNP main effect."""
    pvalues = np.ones(xw.shape[1], dtype=np.float64)
    if environments.shape[1] == 0:
        return pvalues
    for index in np.flatnonzero(main_valid):
        residual_snp = residualize_against_q(q_base, xw[:, [index]])
        q_reduced = np.column_stack((q_base, residual_snp / np.linalg.norm(residual_snp)))
        interaction = x_raw[:, [index]] * environments
        interaction_w = whiten_with_eigendecomposition(interaction, eigvecs, eigvals, delta)
        interaction_res = residualize_against_q(q_reduced, interaction_w)
        rank = np.linalg.matrix_rank(interaction_res, tol=1e-10)
        residual_df = len(yw) - q_reduced.shape[1] - rank
        if rank == 0 or residual_df < 1:
            continue
        q_interaction, _, _ = linalg.qr(interaction_res, mode="economic", pivoting=True)
        q_full = np.column_stack((q_reduced, q_interaction[:, :rank]))
        y_residual = residualize_against_q(q_full, yw.reshape(-1, 1)).ravel()
        rss_full = max(float(y_residual @ y_residual), 1e-12)
        improvement = max(float(main_rss[index] - rss_full), 0.0)
        pvalues[index] = stats.f.sf((improvement / rank) / (rss_full / residual_df), rank, residual_df)
    return pvalues


def build_weights(args: argparse.Namespace, task: common.SplitTask) -> dict[str, Any]:
    prepared = common.prepare_model_data(
        task,
        input_mode="dosage",
        dosage_npz=args.dosage_npz,
        snp_index_csv=args.snp_index_csv,
        environment_csv=args.environment_csv,
        environment_schema_json=args.environment_schema_json,
    )
    train_frame = prepared.frames["train"].reset_index(drop=True)
    train_rows = prepared.material_rows["train"]
    x_records = prepared.dosage_standardized[train_rows].astype(np.float64, copy=False)
    y = prepared.phenotype_standardized["train"].astype(np.float64, copy=False)
    env_dummies, env_terms = one_hot_drop_first(train_frame["environment_id"])
    unique_rows = np.asarray(sorted(set(map(int, train_rows))), dtype=np.int64)
    pcs, pc_summary = record_pcs(
        prepared.dosage_standardized, unique_rows, train_rows, args.n_pcs
    )
    covariates = np.column_stack(
        [np.ones(len(y), dtype=np.float64), env_dummies, pcs]
    )
    rank_base = int(np.linalg.matrix_rank(covariates, tol=1e-10))
    if rank_base >= len(y) - 2:
        raise ValueError("Train-only null design leaves too few residual degrees of freedom")
    kinship = kinship_from_records(x_records, args.ridge)
    eigvals, eigvecs = np.linalg.eigh(kinship)
    eigvals = np.maximum(eigvals, 0.0)
    delta, delta_grid = estimate_delta(
        y,
        covariates,
        eigvecs,
        eigvals,
        args.delta_min_log10,
        args.delta_max_log10,
        args.delta_grid_size,
    )
    yw = whiten_with_eigendecomposition(y.reshape(-1, 1), eigvecs, eigvals, delta).ravel()
    cov_w = whiten_with_eigendecomposition(covariates, eigvecs, eigvals, delta)
    env_w = whiten_with_eigendecomposition(env_dummies, eigvecs, eigvals, delta)
    if args.interaction_whitening == "joint":
        q_base, _, _ = linalg.qr(cov_w, mode="economic", pivoting=True)
        q_base = q_base[:, :rank_base]
    else:
        q_base, _ = np.linalg.qr(cov_w, mode="reduced")
    y_base_res = residualize_against_q(q_base, yw.reshape(-1, 1)).ravel()
    rss_base = max(float(y_base_res @ y_base_res), 1e-12)
    n_snps = x_records.shape[1]
    p_main = np.ones(n_snps, dtype=np.float64)
    p_gxe = np.ones(n_snps, dtype=np.float64)
    chunk_size = int(args.chunk_size)
    for start in range(0, n_snps, chunk_size):
        end = min(start + chunk_size, n_snps)
        x_raw = x_records[:, start:end]
        xw = whiten_with_eigendecomposition(x_raw, eigvecs, eigvals, delta)
        main_p, main_rss, main_valid = main_effect_pvalues(
            xw, yw, q_base, rss_base, rank_base
        )
        if args.interaction_whitening == "joint":
            gxe_p = joint_interaction_pvalues(
                x_raw, xw, yw, env_dummies, q_base, main_rss, main_valid, eigvecs, eigvals, delta
            )
        else:
            gxe_p = interaction_pvalues(xw, yw, env_w, q_base, rank_base, main_rss, main_valid)
        p_main[start:end] = main_p
        p_gxe[start:end] = gxe_p
    g_weight, g_transform = p_to_weight(
        p_main, args.weight_percentile_scale, args.weight_raw_clip
    )
    gxe_weight, gxe_transform = p_to_weight(
        p_gxe, args.weight_percentile_scale, args.weight_raw_clip
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "p_main.npy", p_main.astype(np.float32))
    np.save(out / "p_gxe.npy", p_gxe.astype(np.float32))
    np.save(out / "g_weight.npy", g_weight)
    np.save(out / "gxe_weight.npy", gxe_weight)
    pd.DataFrame({"marker_id": prepared.dosage.marker_ids.astype(str), "p_main": p_main, "p_gxe": p_gxe, "g_weight": g_weight, "gxe_weight": gxe_weight}).to_csv(
        out / "snp_weight_table.csv", index=False
    )
    delta_grid.to_csv(out / "delta_grid_search.csv", index=False)
    audit = {
        "weight_source": "train_only_emmax_style_lmm",
        "task": common.task_identity(task),
        "train_sample_count": int(len(train_frame)),
        "train_material_count": int(len(unique_rows)),
        "validation_sample_count_used": 0,
        "test_sample_count_used": 0,
        "validation_test_phenotypes_used": False,
        "model_formula": "y ~ SNP + environment_id + SNP:environment_id + PC1..PCk + material_kinship",
        "main_effect_test": "SNP coefficient after train environment and PC covariates",
        "gxe_test": "joint SNP x train-environment interaction F test after SNP main effect",
        "interaction_whitening": args.interaction_whitening,
        "environment_terms": env_terms,
        "pc_summary": pc_summary,
        "kinship": {
            "scope": "train records only, using train-standardized SNP dosage",
            "shape": list(kinship.shape),
            "eig_min": float(eigvals.min()),
            "eig_max": float(eigvals.max()),
            "selected_delta": float(delta),
        },
        "design": {
            "n_records": int(len(y)),
            "n_snps": int(n_snps),
            "base_covariate_count": int(covariates.shape[1]),
            "base_rank": rank_base,
            "interaction_df_max": int(env_dummies.shape[1]),
        },
        "transforms": {"g_weight": g_transform, "gxe_weight": gxe_transform},
        "outputs": {
            "g_weight_npy": str(out / "g_weight.npy"),
            "gxe_weight_npy": str(out / "gxe_weight.npy"),
            "p_main_npy": str(out / "p_main.npy"),
            "p_gxe_npy": str(out / "p_gxe.npy"),
        },
    }
    common.write_json(out / "emmax_weight_audit.json", audit)
    return audit


def main() -> None:
    args = parser_for().parse_args()
    task = common.resolve_task_from_args(args)
    if not task.available:
        if not args.allow_unavailable:
            raise common.UnavailableTaskError(
                f"Task {task.task_id}/{task.split_task_id} has available=false"
            )
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        payload = common.unavailable_task_payload(task, "V15-Dosage-TrainOnlyEMMAX")
        common.write_json(Path(args.output_dir) / "unavailable_task.json", payload)
        print(json.dumps(common.json_safe(payload), indent=2, ensure_ascii=False))
        return
    audit = build_weights(args, task)
    print(json.dumps(common.json_safe(audit), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
