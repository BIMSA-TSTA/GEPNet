#!/usr/bin/env python3
# vendored from v15_pcc3_component_ablation_fip_g2f_env_g_and_e_seed3407 (Fig5: D enabled)
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import ast
import inspect
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats


ROOT = Path("/home/dcyang/g+e")
PROJECT = ROOT / "GE_model_three_model_comparison"

PACKAGE_ROOT = Path(__file__).resolve().parent
ARCHITECTURE_DIR = PACKAGE_ROOT / "architecture"
V15_SCRIPT = ARCHITECTURE_DIR / "cross_attention_model.py"

TRAIN_MASTER = (
    PROJECT / "data/paper109"
    / "exgep_training_master_paper109_no_genotype.csv"
)

TEST_MASTER = (
    PROJECT / "data/paper109"
    / "exgep_testing_master_2022_23env_no_genotype.csv"
)

SNP_DIR = PROJECT / "data/processed/snp_all"
if not SNP_DIR.is_dir():
    SNP_DIR = ROOT / "data/processed/snp_all"

G_WEIGHT = (
    ROOT / "data/processed/mlm_gxe_gwas/full_main"
    / "full_snp_EMMAX_G_weight.npy"
)

GXE_WEIGHT = (
    ROOT / "data/processed/mlm_gxe_gwas/full_interaction"
    / "full_snp_EMMAX_GE_weight.npy"
)

GWAS_INDEX = (
    ROOT / "data/processed/mlm_gxe_gwas/full_main"
    / "main_effect_gwas.csv"
)


class CapturePatchedBase(ast.NodeTransformer):
    """Replace the final call to base.main() with a capture of the patched base module."""

    def __init__(self) -> None:
        self.replaced = 0

    def visit_Expr(self, node: ast.Expr):
        self.generic_visit(node)

        value = node.value

        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "main"
            and isinstance(value.func.value, ast.Name)
        ):
            base_name = value.func.value.id

            assignment = ast.Assign(
                targets=[
                    ast.Subscript(
                        value=ast.Call(
                            func=ast.Name(id="globals", ctx=ast.Load()),
                            args=[],
                            keywords=[],
                        ),
                        slice=ast.Constant("_CAPTURED_V15_BASE"),
                        ctx=ast.Store(),
                    )
                ],
                value=ast.Name(id=base_name, ctx=ast.Load()),
            )

            self.replaced += 1

            return [
                ast.copy_location(assignment, node),
                ast.copy_location(ast.Return(value=None), node),
            ]

        return node


def load_patched_v15_base(args):
    """Load the exact latest ConcatLinearFusion -> one FusedCA architecture."""
    from dataclasses import replace
    if not ARCHITECTURE_DIR.is_dir():
        raise FileNotFoundError(ARCHITECTURE_DIR)
    sys.path.insert(0, str(ARCHITECTURE_DIR))
    import fusion_model as fusion

    # Enforce the final full V15-A branch configuration.
    fusion.original.CFG = replace(
        fusion.original.CFG,
        variant="A",
        disable_gxe_branch=False,
        disable_g_main_branch=False,
    )
    base = fusion.original.base

    def instantiate_concatlinear(
        args,
        n_snps,
        env_dim,
        g_weight,
        gxe_weight,
        block_starts,
        block_ends,
        block_chrom_ids,
        n_chromosomes,
        snp_mean,
        snp_std,
        device,
    ):
        return fusion.instantiate_model_fusion_ablation(
            args=args,
            n_snps=n_snps,
            env_dim=env_dim,
            g_weight=g_weight,
            gxe_weight=gxe_weight,
            block_starts=block_starts,
            block_ends=block_ends,
            block_chrom_ids=block_chrom_ids,
            n_chromosomes=n_chromosomes,
            snp_mean=snp_mean,
            snp_std=snp_std,
            device=device,
            fusion_mode="concat_linear",
        )

    base.instantiate_model = instantiate_concatlinear
    base.run_epoch_v13 = fusion.teacher.run_epoch_v15_teacher_ordergate
    print(f"Architecture source: {fusion.__file__}", flush=True)
    print("Fusion: G + Linear([GxE || Dominance || Heterozygosity])", flush=True)
    print("Post-fusion: one Fused Environment Cross-Attention", flush=True)
    return base


def call_by_signature(function, values: dict[str, Any]):
    aliases = {
        "macro_pcc_weight": "pcc_loss_weight",
        "macro_pcc_loss_weight": "pcc_loss_weight",
        "macro_pcc_min_group_size": "min_group_size",
        "minimum_group_size": "min_group_size",
        "is_train": "train",
        "cross_attention_heads": "cross_attn_heads",
    }

    kwargs: dict[str, Any] = {}
    missing: list[str] = []

    signature = inspect.signature(function)

    for name, parameter in signature.parameters.items():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        value_name = name

        if value_name not in values:
            value_name = aliases.get(name, name)

        if value_name in values:
            kwargs[name] = values[value_name]

        elif parameter.default is inspect.Parameter.empty:
            missing.append(name)

    if missing:
        raise TypeError(
            f"Cannot call {function.__name__}. Missing arguments: {missing}\n"
            f"Function signature: {signature}"
        )

    return function(**kwargs)


def read_fold_split(
    split_path: Path,
    train_df: pd.DataFrame,
    fold_id: int,
):
    split = pd.read_csv(split_path, low_memory=False)

    required = {"row_index_in_train_df", "fold"}
    missing = required - set(split.columns)

    if missing:
        raise ValueError(
            f"The ten-fold split is missing columns: {sorted(missing)}"
        )

    if len(split) != len(train_df):
        raise ValueError(
            f"Split rows={len(split)}, "
            f"training rows={len(train_df)}"
        )

    split = (
        split.sort_values("row_index_in_train_df")
        .reset_index(drop=True)
    )

    expected = np.arange(len(train_df), dtype=int)

    if not np.array_equal(
        split["row_index_in_train_df"].to_numpy(dtype=int),
        expected,
    ):
        raise ValueError(
            "row_index_in_train_df must cover 0 through n-1"
        )

    folds = pd.to_numeric(
        split["fold"], errors="raise"
    ).to_numpy(dtype=int)

    train_idx = np.flatnonzero(folds != fold_id)
    validation_idx = np.flatnonzero(folds == fold_id)

    if len(train_idx) == 0 or len(validation_idx) == 0:
        raise ValueError(
            f"Fold {fold_id} has an empty training or validation set"
        )

    return split, train_idx, validation_idx


def read_env_split(
    split_path: Path,
    train_master: pd.DataFrame,
    train_df: pd.DataFrame,
    target_env: str,
    env_col: str,
    hybrid_col: str,
):
    split = pd.read_csv(split_path, low_memory=False)

    if "target_env" not in split.columns:
        split["target_env"] = target_env

    required = {
        "row_index",
        env_col,
        hybrid_col,
        "split",
        "target_env",
        "hybrid_seen_in_other_envs",
    }

    missing = required - set(split.columns)

    if missing:
        raise ValueError(
            f"The environment holdout split is missing columns: {sorted(missing)}"
        )

    if len(split) != len(train_master):
        raise ValueError(
            f"Environment holdout split rows={len(split)}, "
            f"historical master rows={len(train_master)}"
        )

    split = split.sort_values("row_index").reset_index(drop=True)
    expected = np.arange(len(train_master), dtype=int)

    if not np.array_equal(
        split["row_index"].to_numpy(dtype=int),
        expected,
    ):
        raise ValueError(
            "Environment holdout row_index must cover 0 through n-1"
        )

    if len(train_df) != len(train_master):
        raise RuntimeError(
            "Every historical record in the environment holdout must have a phenotype and a matched SNP row."
        )

    if not np.array_equal(
        train_df["original_row_index"].to_numpy(dtype=int),
        expected,
    ):
        raise RuntimeError(
            "The historical row order changed in the environment holdout."
        )

    if not np.array_equal(
        split[env_col].astype(str).to_numpy(),
        train_master[env_col].astype(str).to_numpy(),
    ):
        raise ValueError("Environment holdout Env does not match the historical master")

    if not np.array_equal(
        split[hybrid_col].astype(str).to_numpy(),
        train_master[hybrid_col].astype(str).to_numpy(),
    ):
        raise ValueError("Environment holdout Hybrid does not match the historical master")

    if set(split["target_env"].astype(str)) != {target_env}:
        raise ValueError(
            "The target_env in the environment holdout split does not match the command line"
        )

    train_idx = np.flatnonzero(split["split"].eq("train"))

    validation_idx = np.flatnonzero(
        split["split"].eq("inner_validation")
    )

    target_idx = np.flatnonzero(
        split["split"].eq("target_test")
    )

    if min(
        len(train_idx),
        len(validation_idx),
        len(target_idx),
    ) == 0:
        raise ValueError(
            "Environment holdout train, inner_validation, or target_test is empty"
        )

    train_envs = set(
        train_df.iloc[train_idx][env_col].astype(str)
    )

    validation_envs = set(
        train_df.iloc[validation_idx][env_col].astype(str)
    )

    target_envs = set(
        train_df.iloc[target_idx][env_col].astype(str)
    )

    if "environment_cluster" in split.columns:
        train_envs = set(split.loc[train_idx, "environment_cluster"].astype(str))
        validation_envs = set(split.loc[validation_idx, "environment_cluster"].astype(str))
        target_envs = set(split.loc[target_idx, "environment_cluster"].astype(str))

    if target_env in train_envs:
        raise RuntimeError(
            f"Target environment {target_env} occurs in the training set"
        )

    if target_env in validation_envs:
        raise RuntimeError(
            f"Target environment {target_env} occurs in the inner validation set"
        )

    if target_envs != {target_env}:
        raise RuntimeError(
            f"Unexpected target_test environments: {sorted(target_envs)}"
        )

    return split, train_idx, validation_idx, target_idx


def set_sampler_epoch(loader, epoch: int):
    objects = [
        getattr(loader, "batch_sampler", None),
        getattr(loader, "sampler", None),
    ]

    for obj in objects:
        if obj is not None and hasattr(obj, "set_epoch"):
            obj.set_epoch(epoch)


def run_epoch(
    base,
    args,
    *,
    model,
    loader,
    optimizer,
    scaler,
    device,
    train,
    y_mean,
    y_std,
    use_amp,
):
    values = {
        "model": model,
        "loader": loader,
        "optimizer": optimizer,
        "scaler": scaler,
        "device": device,
        "train": train,
        "y_mean": y_mean,
        "y_std": y_std,
        "use_amp": use_amp,

        "pcc_loss_weight": args.pcc_loss_weight,
        "global_mse_weight": args.global_mse_weight,
        "within_env_weight": args.within_env_weight,
        "rank_weight": args.rank_weight,
        "gate_l2_weight": args.gate_l2_weight,
        "rmse_weight": getattr(args, "rmse_weight", 0.5),
        "min_group_size": args.min_group_size,
    }

    result = call_by_signature(
        base.run_epoch_v13,
        values,
    )

    if not isinstance(result, tuple) or len(result) != 3:
        raise RuntimeError(
            "run_epoch_v13 did not return (stats, y_true, y_pred)"
        )

    return result


def build_model(
    base,
    args,
    *,
    n_snps,
    env_dim,
    g_weight,
    gxe_weight,
    block_starts,
    block_ends,
    block_chrom_ids,
    n_chromosomes,
    snp_mean,
    snp_std,
    device,
):
    values = {
        "args": args,
        "n_snps": n_snps,
        "env_dim": env_dim,
        "g_weight": g_weight,
        "gxe_weight": gxe_weight,
        "block_starts": block_starts,
        "block_ends": block_ends,
        "block_chrom_ids": block_chrom_ids,
        "n_chromosomes": n_chromosomes,
        "snp_mean": snp_mean,
        "snp_std": snp_std,
        "device": device,
    }

    return call_by_signature(
        base.instantiate_model,
        values,
    )


def add_prediction_columns(
    dataframe: pd.DataFrame,
    result: dict[str, np.ndarray],
):
    output = dataframe.copy().reset_index(drop=True)

    output["predicted_Yield_Mg_ha"] = np.asarray(
        result["prediction"],
        dtype=float,
    )

    n = len(output)

    for name, values in result.items():
        if name == "prediction":
            continue

        array = np.asarray(values)

        if array.ndim == 1 and len(array) == n:
            output[name] = array

    return output


def evaluate_prediction(
    base,
    dataframe: pd.DataFrame,
    target_col: str,
    env_col: str,
):
    valid = (
        dataframe[target_col].notna()
        & dataframe["predicted_Yield_Mg_ha"].notna()
    )

    subset = dataframe.loc[valid].copy()

    pooled = base.regression_metrics(
        subset[target_col].to_numpy(dtype=float),
        subset["predicted_Yield_Mg_ha"].to_numpy(dtype=float),
    )

    group_table, group_summary = (
        base.grouped_regression_metrics(
            subset,
            target_col,
            "predicted_Yield_Mg_ha",
            env_col,
        )
    )

    return pooled, group_table, group_summary



def _safe_standardize_matrix(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float32)
    finite = np.isfinite(x)
    counts = finite.sum(axis=0).astype(np.float64)
    sums = np.where(finite, x, 0.0).sum(axis=0, dtype=np.float64)
    means = np.divide(sums, np.maximum(counts, 1.0))
    x = np.where(finite, x, means.astype(np.float32))
    stds = x.std(axis=0, dtype=np.float64)
    stds[~np.isfinite(stds)] = 1.0
    stds[stds <= 1e-6] = 1.0
    z = ((x - means.astype(np.float32)) / stds.astype(np.float32)).astype(np.float32)
    return z, means.astype(np.float32), stds.astype(np.float32)


def _residualize(q: np.ndarray, a: np.ndarray) -> np.ndarray:
    if q.size == 0:
        return a
    return a - q @ (q.T @ a)


def _weights_from_pvalues(pvals: np.ndarray, clip: float, percentile: float) -> tuple[np.ndarray, dict[str, Any]]:
    pvals = np.asarray(pvals, dtype=np.float64)
    pvals[~np.isfinite(pvals)] = 1.0
    pvals = np.clip(pvals, np.finfo(np.float64).tiny, 1.0)
    score = -np.log10(pvals)
    score = np.clip(score, 0.0, float(clip))
    positive = score[score > 0]
    if positive.size:
        scale = float(np.percentile(positive, percentile))
    else:
        scale = 1.0
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    weight = (1.0 + score / scale).astype(np.float32)
    return weight, {
        "transform": "1 + clipped(-log10(p)) / train_positive_percentile",
        "raw_clip": float(clip),
        "positive_percentile": float(percentile),
        "scale": float(scale),
        "raw_min": float(np.nanmin(score)) if score.size else None,
        "raw_max": float(np.nanmax(score)) if score.size else None,
        "weight_min": float(np.nanmin(weight)) if weight.size else None,
        "weight_max": float(np.nanmax(weight)) if weight.size else None,
        "weight_mean": float(np.nanmean(weight)) if weight.size else None,
    }


def _make_env_dummies(labels: np.ndarray) -> tuple[np.ndarray, list[str]]:
    labels = np.asarray(labels).astype(str)
    levels = sorted(pd.unique(labels).tolist())
    if len(levels) <= 1:
        return np.zeros((len(labels), 0), dtype=np.float64), levels
    columns = []
    for level in levels[1:]:
        columns.append((labels == level).astype(np.float64))
    return np.column_stack(columns).astype(np.float64), levels


def compute_trainonly_gwas_weights(
    *,
    memmap_path: Path,
    memmap_shape: tuple[int, int],
    train_snp_rows: np.ndarray,
    train_y: np.ndarray,
    train_env_labels: np.ndarray,
    output_dir: Path,
    chunk_size: int,
    n_pcs: int,
    pc_snps: int,
    max_rows: int,
    clip: float,
    percentile: float,
    seed: int,
    force_recompute: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Fast train-only fixed-environment GWAS/GxE prior weights for paper109.

    This is intentionally the same scalable idea as the earlier paper109 G/GxE
    weight script:
      main: y ~ environment + SNP
      gxe:  y ~ environment + SNP + SNP:environment

    Implementation detail:
      - only rows in the current training partition are used;
      - environment fixed effects are absorbed by within-environment centering;
      - SNP main effect is a common-slope test across train environments;
      - SNPxenvironment is a nested F test comparing common slope versus
        environment-specific slopes;
      - no validation/test phenotypes, no PC, no kinship LMM.

    The function keeps the old output filenames so the downstream V15 training
    code can remain unchanged.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    train_snp_rows = np.asarray(train_snp_rows, dtype=np.int64)
    y_all = np.asarray(train_y, dtype=np.float64)
    env_all = np.asarray(train_env_labels).astype(str)

    finite = np.isfinite(y_all)
    train_snp_rows = train_snp_rows[finite]
    y_all = y_all[finite]
    env_all = env_all[finite]

    if max_rows and len(train_snp_rows) > max_rows:
        chosen = np.sort(rng.choice(len(train_snp_rows), size=max_rows, replace=False))
        scan_rows = train_snp_rows[chosen]
        scan_y = y_all[chosen]
        scan_env = env_all[chosen]
    else:
        chosen = None
        scan_rows = train_snp_rows
        scan_y = y_all
        scan_env = env_all

    n_records = int(len(scan_rows))
    n_snps = int(memmap_shape[1])
    if n_records < 10:
        raise ValueError(f"Too few train rows for train-only fast GWAS: {n_records}")

    # Stable order makes each train environment contiguous for np.add.reduceat.
    order = np.argsort(scan_env.astype(str), kind="stable")
    scan_rows = scan_rows[order]
    scan_y = scan_y[order]
    scan_env = scan_env[order]
    env_codes, env_levels_arr = pd.factorize(scan_env, sort=False)
    env_levels = [str(x) for x in env_levels_arr.tolist()]
    env_counts = np.bincount(env_codes).astype(np.int64)
    env_starts = np.r_[0, np.cumsum(env_counts)[:-1]]
    n_envs = int(len(env_levels))

    if n_envs < 2:
        raise ValueError("Train-only fast GxE GWAS requires at least two train environments")

    sum_y = np.add.reduceat(scan_y, env_starts)
    mean_y = sum_y / np.maximum(env_counts, 1)
    y_centered = scan_y - mean_y[env_codes]
    syy_e = np.add.reduceat(y_centered * y_centered, env_starts)
    syy = float(syy_e.sum())
    if not np.isfinite(syy) or syy <= 1e-12:
        raise ValueError("Train phenotype has near-zero within-environment variance")

    cache_hasher = hashlib.sha256()
    cache_hasher.update(np.asarray(scan_rows, dtype=np.int64).tobytes())
    cache_hasher.update(np.asarray(scan_y, dtype=np.float32).tobytes())
    cache_hasher.update("\n".join(map(str, scan_env)).encode("utf-8"))
    cache_key = {
        "version": "paper109_train_only_fast_fixed_environment_gwas_cache_v1",
        "memmap_path": str(memmap_path),
        "memmap_shape": [int(memmap_shape[0]), int(memmap_shape[1])],
        "n_snps": int(n_snps),
        "train_row_count_total": int(len(train_snp_rows)),
        "train_row_count_used_for_gwas": int(n_records),
        "max_rows_argument": int(max_rows),
        "chunk_size": int(chunk_size),
        "n_pcs_argument_ignored": int(n_pcs),
        "pc_snps_argument_ignored": int(pc_snps),
        "clip": float(clip),
        "percentile": float(percentile),
        "seed": int(seed),
        "scan_data_sha256": cache_hasher.hexdigest(),
    }

    audit_path = output_dir / "trainonly_gwas_weight_audit.json"
    g_path = output_dir / "g_weight.npy"
    gxe_path = output_dir / "gxe_weight.npy"
    if not force_recompute and audit_path.exists() and g_path.exists() and gxe_path.exists():
        try:
            cached_audit = json.loads(audit_path.read_text(encoding="utf-8"))
            if cached_audit.get("cache_key") == cache_key:
                print(f"Using cached train-only fast fixed-env GWAS weights: {output_dir}", flush=True)
                g_weight = np.load(g_path).astype(np.float32)
                gxe_weight = np.load(gxe_path).astype(np.float32)
                g_transform = cached_audit["transforms"]["g_weight"]
                gxe_transform = cached_audit["transforms"]["gxe_weight"]
                g_info = {
                    "mode": "train_only_fast_fixed_environment_gwas_cached",
                    **g_transform,
                    "audit_json": str(audit_path),
                    "cache_hit": True,
                }
                gxe_info = {
                    "mode": "train_only_fast_fixed_environment_gwas_cached",
                    **gxe_transform,
                    "audit_json": str(audit_path),
                    "cache_hit": True,
                }
                cached_audit["cache_hit_on_this_run"] = True
                return g_weight, gxe_weight, g_info, gxe_info, cached_audit
            print(f"Cached train-only GWAS weights exist but cache key changed; recomputing: {output_dir}", flush=True)
        except Exception as exc:
            print(f"Could not use cached train-only GWAS weights ({exc}); recomputing: {output_dir}", flush=True)

    print(
        f"Computing train-only fast fixed-env GWAS weights: records={n_records}, envs={n_envs}, snps={n_snps}, chunk={chunk_size}",
        flush=True,
    )
    mm = np.memmap(memmap_path, dtype=np.float32, mode="r", shape=memmap_shape)

    p_main = np.ones(n_snps, dtype=np.float64)
    p_gxe = np.ones(n_snps, dtype=np.float64)
    beta_main = np.zeros(n_snps, dtype=np.float32)
    valid_env_count = np.zeros(n_snps, dtype=np.int16)
    zero_variance = np.zeros(n_snps, dtype=bool)
    all_nan = np.zeros(n_snps, dtype=bool)

    df_main = max(n_records - n_envs - 1, 1)

    for start in range(0, n_snps, int(chunk_size)):
        end = min(start + int(chunk_size), n_snps)
        x = np.asarray(mm[scan_rows, start:end], dtype=np.float32)

        nan_all = np.isnan(x).all(axis=0)
        med = np.nanmedian(x, axis=0)
        med = np.nan_to_num(med, nan=0.0).astype(np.float32)
        bad = ~np.isfinite(x)
        if bad.any():
            x[bad] = med[np.where(bad)[1]]

        sx = np.add.reduceat(x, env_starts, axis=0)
        mx = sx / np.maximum(env_counts[:, None], 1)
        xc = x - mx[env_codes]

        sxx_e = np.add.reduceat(xc * xc, env_starts, axis=0)
        sxy_e = np.add.reduceat(xc * y_centered[:, None], env_starts, axis=0)
        sxx = sxx_e.sum(axis=0)
        sxy = sxy_e.sum(axis=0)

        unusable = nan_all | (~np.isfinite(sxx)) | (sxx <= 1e-12)
        usable = ~unusable

        beta = np.zeros(end - start, dtype=np.float64)
        beta[usable] = sxy[usable] / sxx[usable]
        beta_main[start:end] = beta.astype(np.float32)

        sse0 = np.maximum(syy - (sxy * sxy / np.maximum(sxx, 1e-300)), 1e-12)
        t = np.zeros(end - start, dtype=np.float64)
        t[usable] = beta[usable] / np.sqrt(np.maximum(sse0[usable] / df_main / sxx[usable], 1e-300))
        pg = np.ones(end - start, dtype=np.float64)
        pg[usable] = 2.0 * stats.t.sf(np.abs(t[usable]), df_main)

        valid_env = sxx_e > 1e-12
        k = valid_env.sum(axis=0)
        gain = np.sum(
            np.where(valid_env, sxy_e * sxy_e / np.maximum(sxx_e, 1e-300), 0.0),
            axis=0,
        )
        sse1 = np.maximum(syy - gain, 1e-12)
        df_num = k - 1
        df_den = n_records - n_envs - k
        ok = usable & (df_num > 0) & (df_den > 0) & np.isfinite(sse1) & (sse1 > 0)
        f_val = np.zeros(end - start, dtype=np.float64)
        f_val[ok] = np.maximum((sse0[ok] - sse1[ok]) / df_num[ok], 0.0) / (sse1[ok] / df_den[ok])
        pge = np.ones(end - start, dtype=np.float64)
        pge[ok] = stats.f.sf(np.maximum(f_val[ok], 0.0), df_num[ok], df_den[ok])

        p_main[start:end] = np.clip(np.nan_to_num(pg, nan=1.0, posinf=1.0, neginf=1.0), np.finfo(np.float64).tiny, 1.0)
        p_gxe[start:end] = np.clip(np.nan_to_num(pge, nan=1.0, posinf=1.0, neginf=1.0), np.finfo(np.float64).tiny, 1.0)
        p_main[start:end][unusable] = 1.0
        p_gxe[start:end][~ok] = 1.0
        valid_env_count[start:end] = k.astype(np.int16)
        zero_variance[start:end] = unusable
        all_nan[start:end] = nan_all

        print(f"Fast fixed-env GWAS chunk {start}:{end} / {n_snps}", flush=True)

    g_weight, g_transform = _weights_from_pvalues(p_main, clip=clip, percentile=percentile)
    gxe_weight, gxe_transform = _weights_from_pvalues(p_gxe, clip=clip, percentile=percentile)

    np.save(output_dir / "g_weight.npy", g_weight)
    np.save(output_dir / "gxe_weight.npy", gxe_weight)
    np.save(output_dir / "p_main.npy", p_main.astype(np.float32))
    np.save(output_dir / "p_gxe.npy", p_gxe.astype(np.float32))
    np.save(output_dir / "beta_main.npy", beta_main)
    np.save(output_dir / "valid_env_count.npy", valid_env_count)

    audit = {
        "weight_source": "paper109_train_only_fast_fixed_environment_gwas",
        "validation_test_phenotypes_used": False,
        "validation_sample_count_used": 0,
        "test_sample_count_used": 0,
        "model_formula_main": "y ~ environment_id + SNP; implemented by within-environment centering",
        "model_formula_gxe": "y ~ environment_id + SNP + SNP:environment_id; nested F test of common versus environment-specific SNP slopes",
        "main_effect_test": "common SNP slope t test after absorbing train environment fixed effects",
        "gxe_test": "nested F test: common SNP slope versus train-environment-specific SNP slopes",
        "pc_used": False,
        "pc_reason": "disabled for the fast paper109 scan; CLI PC arguments are retained for compatibility but ignored",
        "kinship_lmm": False,
        "kinship_lmm_reason": "this is a fast fixed-environment GWAS prior, not EMMAX/LMM; used because paper109 has 427k SNPs and many records per fold",
        "train_row_count_total": int(len(train_snp_rows)),
        "train_row_count_used_for_gwas": int(n_records),
        "max_rows_argument": int(max_rows),
        "subsampled_for_gwas": bool(chosen is not None),
        "n_snps": int(n_snps),
        "n_train_environments": int(n_envs),
        "environment_levels": env_levels,
        "environment_counts": {env_levels[i]: int(env_counts[i]) for i in range(n_envs)},
        "df_main": int(df_main),
        "transforms": {
            "g_weight": g_transform,
            "gxe_weight": gxe_transform,
        },
        "cache_key": cache_key,
        "cache_hit_on_this_run": False,
        "outputs": {
            "g_weight_npy": str(output_dir / "g_weight.npy"),
            "gxe_weight_npy": str(output_dir / "gxe_weight.npy"),
            "p_main_npy": str(output_dir / "p_main.npy"),
            "p_gxe_npy": str(output_dir / "p_gxe.npy"),
            "beta_main_npy": str(output_dir / "beta_main.npy"),
            "valid_env_count_npy": str(output_dir / "valid_env_count.npy"),
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    g_info = {"mode": "train_only_fast_fixed_environment_gwas", **g_transform, "audit_json": str(audit_path)}
    gxe_info = {"mode": "train_only_fast_fixed_environment_gwas", **gxe_transform, "audit_json": str(audit_path)}
    return g_weight, gxe_weight, g_info, gxe_info, audit


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=["env", "g_and_e", "final2022"],
        required=True,
    )

    parser.add_argument("--fold-id", type=int, default=0)
    parser.add_argument("--target-env", default=None)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--g-weight-path", type=Path, required=True)
    parser.add_argument("--gxe-weight-path", type=Path, required=True)
    parser.add_argument("--gwas-snp-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--trainonly-gwas-chunk-size", type=int, default=256)
    parser.add_argument("--trainonly-gwas-n-pcs", type=int, default=3)
    parser.add_argument("--trainonly-gwas-pc-snps", type=int, default=5000)
    parser.add_argument("--trainonly-gwas-max-rows", type=int, default=0, help="0 means use all train rows; positive value samples train rows for GWAS weight estimation only.")
    parser.add_argument("--trainonly-gwas-clip", type=float, default=12.0)
    parser.add_argument("--trainonly-gwas-percentile", type=float, default=95.0)
    parser.add_argument("--trainonly-gwas-seed", type=int, default=None)
    parser.add_argument("--trainonly-gwas-force-recompute", action="store_true")
    parser.add_argument(
        "--full-data-refit", action="store_true",
        help=("Use every discovery record in the optimization loss and save the "
              "fixed final epoch. Validation is diagnostics-only and never selects a checkpoint."),
    )

    parser.add_argument(
        "--architecture-mode",
        choices=["full", "no_gxe", "no_g"],
        default="full",
        help="full keeps all branches; no_gxe removes explicit GxE GWAS branch; no_g removes G-main branch.",
    )


    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--pcc-loss-weight", type=float, default=1.50)
    parser.add_argument("--rmse-weight", type=float, default=0.5)
    parser.add_argument("--base-gxe-scale", type=float, default=0.49)
    parser.add_argument("--gate-delta", type=float, default=0.10)
    parser.add_argument("--gate-l2-weight", type=float, default=0.01)

    args = parser.parse_args()

    if args.scenario == "env" and not args.target_env:
        parser.error("The environment holdout requires --target-env")

    # ========================================================
    # Use the fixed final V15-A configuration.
    # ========================================================

    fixed_parameters = {
        "lr": 1e-4,
        "weight_decay": 1e-4,

        "block_size": 2048,
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "dropout": 0.15,

        "base_gxe_scale": 0.49,
        "gate_delta": 0.10,
        "gate_l2_weight": 0.0,

        "dominance_mode": "auto",
        "genotype_integer_tolerance": 0.05,
        "genotype_diagnostic_hybrids": 64,
        "genotype_diagnostic_snps": 20000,

        "dominance_init_scale": 0.05,
        "dominance_max_scale": 0.25,

        "heterozygosity_init_scale": 0.05,
        "heterozygosity_max_scale": 0.25,

        "disable_dominance": False,
        "disable_heterozygosity": False,

        "use_film": False,
        "film_gamma_scale": 0.10,
        "film_beta_scale": 0.10,

        "no_snp_standardize": False,

        "variant": "A",

        "cross_attn_heads": 4,
        "cross_attention_heads": 4,
        "cross_attn_dropout": 0.15,

        "branch_residual_init": 0.05,
        "branch_residual_max": 0.25,

        "genome_cross_residual_init": 0.05,
        "genome_cross_residual_max": 0.25,

        "pcc_loss_weight": args.pcc_loss_weight,
        "global_mse_weight": args.rmse_weight,
        "within_env_weight": 0.0,
        "rank_weight": 0.0,

        "samples_per_env": 16,
        "min_group_size": 3,
        "macro_pcc_min_group_size": 3,
    }

    for name, value in fixed_parameters.items():
        setattr(args, name, value)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    if args.architecture_mode != "full":
        raise ValueError("Latest formal V15 runner requires --architecture-mode full")
    base = load_patched_v15_base(args)

    print("=" * 90, flush=True)
    print(
        "Model: V15-ConcatLinearFusion-FastEMMAX",
        flush=True,
    )
    print(f"Scenario: {args.scenario}", flush=True)
    print(f"Fold: {args.fold_id}", flush=True)
    print(f"Target environment: {args.target_env}", flush=True)
    print(
        f"Loss weights: MacroPCC={args.pcc_loss_weight:.2f}, "
        f"standardized MSE={args.rmse_weight:.2f}; "
        "within-env centered MSE/rank/gate-L2 are diagnostics only",
        flush=True,
    )
    print("Environment-balanced samples_per_env=16", flush=True)
    print("=" * 90, flush=True)

    base.TRAIN_INDEX = SNP_DIR / "hybrid_snp_train_index.csv"
    base.TEST_INDEX = SNP_DIR / "hybrid_snp_test_index.csv"
    base.TRAIN_MEMMAP = SNP_DIR / "hybrid_snp_train.memmap"
    base.TEST_MEMMAP = SNP_DIR / "hybrid_snp_test.memmap"
    base.META_JSON = SNP_DIR / "snp_all_meta.json"
    base.SNP_MEAN = SNP_DIR / "full_snp_train_mean.npy"
    base.SNP_STD = SNP_DIR / "full_snp_train_std.npy"
    base.SNP_MEDIAN = SNP_DIR / "full_snp_train_median.npy"
    base.SNP_INFO = SNP_DIR / "snp_info.csv"

    required_files = [
        V15_SCRIPT,
        TRAIN_MASTER,
        args.test_csv,
        args.split_csv,
        args.g_weight_path,
        args.gxe_weight_path,
        args.gwas_snp_index,
        base.TRAIN_INDEX,
        base.TEST_INDEX,
        base.TRAIN_MEMMAP,
        base.TEST_MEMMAP,
        base.META_JSON,
        base.SNP_INFO,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(path)

    base.set_seed(args.seed)

    metadata = json.loads(base.META_JSON.read_text())

    n_train_hybrids = int(metadata["n_train_hybrids"])
    n_test_hybrids = int(metadata["n_test_hybrids"])
    n_snps = int(metadata["n_snps"])

    g_weight = None
    gxe_weight = None
    g_weight_info = {"mode": "precomputed_train_only_fast_emmax"}
    gxe_weight_info = {"mode": "precomputed_train_only_fast_emmax"}
    snp_order_info = {"mode": "pending_validation"}

    snp_mean = (
        np.load(base.SNP_MEAN).astype(np.float32)
        if base.SNP_MEAN.exists()
        else None
    )

    snp_std = (
        np.load(base.SNP_STD).astype(np.float32)
        if base.SNP_STD.exists()
        else None
    )

    snp_median = (
        np.load(base.SNP_MEDIAN).astype(np.float32)
        if base.SNP_MEDIAN.exists()
        else None
    )

    if snp_std is not None:
        snp_std[~np.isfinite(snp_std)] = 1.0
        snp_std[snp_std <= 0] = 1.0

    train_master = pd.read_csv(
        TRAIN_MASTER,
        low_memory=False,
    ).reset_index(drop=True)

    test_master = pd.read_csv(
        args.test_csv,
        low_memory=False,
    ).reset_index(drop=True)

    train_df = base.attach_snp_rows(
        train_master,
        base.load_index(base.TRAIN_INDEX),
        "train",
    )

    external_df = base.attach_snp_rows(
        test_master,
        base.load_index(base.TEST_INDEX),
        "test",
    )

    target_col = base.TARGET_COL
    env_col = base.ENV_COL
    hybrid_col = base.HYBRID_COL

    before = len(train_df)

    train_df = (
        train_df[train_df[target_col].notna()]
        .copy()
        .reset_index(drop=True)
    )

    print(
        f"Historical rows={len(train_df)}, "
        f"dropped={before-len(train_df)}",
        flush=True,
    )

    y_all = train_df[target_col].to_numpy(dtype=np.float32)

    snp_rows_all = train_df[
        "snp_row_index"
    ].to_numpy(dtype=np.int64)

    genotype_info = base.inspect_genotype_encoding(
        base.TRAIN_MEMMAP,
        (n_train_hybrids, n_snps),
        snp_rows_all,
        max_hybrids=args.genotype_diagnostic_hybrids,
        max_snps=args.genotype_diagnostic_snps,
        seed=args.seed,
        integer_tolerance=args.genotype_integer_tolerance,
    )

    args.resolved_dominance_mode = (
        genotype_info["recommended_dominance_mode"]
    )

    genotype_info["requested_dominance_mode"] = "auto"
    genotype_info["resolved_dominance_mode"] = (
        args.resolved_dominance_mode
    )

    (
        args.output_dir / "genotype_encoding_diagnostic.json"
    ).write_text(
        json.dumps(
            genotype_info,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if args.scenario in {"g_and_e", "final2022"}:
        (
            split_table,
            train_idx,
            validation_idx,
        ) = read_fold_split(
            args.split_csv,
            train_df,
            args.fold_id,
        )

        if args.full_data_refit:
            train_idx = np.arange(len(train_df), dtype=np.int64)
            validation_idx = train_idx.copy()

        # G_AND_E and Final2022 use the SAME historical inner train/validation split.
        # They differ only in the external target test CSV, allowing legitimate
        # reuse of the train-only Fast-EMMAX weights without target leakage.
        validation_df = (
            train_df.iloc[validation_idx]
            .copy()
            .reset_index(drop=True)
        )

        prediction_df = external_df.copy().reset_index(drop=True)

        combined_other = pd.concat(
            [validation_df, prediction_df],
            ignore_index=True,
        )

        env_train, env_other, env_info = (
            base.build_env_matrix(
                train_df.iloc[train_idx].copy(),
                combined_other,
            )
        )

        env_validation = env_other[:len(validation_df)]
        env_prediction = env_other[len(validation_df):]

        prediction_memmap = base.TEST_MEMMAP
        prediction_shape = (n_test_hybrids, n_snps)

        prediction_snp_rows = prediction_df[
            "snp_row_index"
        ].to_numpy(dtype=np.int64)

        validation_role = (
            "full_data_training_diagnostic_only_no_checkpoint_selection"
            if args.full_data_refit else
            "historical_inner_validation_for_checkpoint_selection"
        )
        prediction_role = ("strict_external_2022_unseen_hybrid_unseen_environment" if args.scenario == "g_and_e" else "all_genotype_matched_external_2022")

    elif args.scenario in {"random10fold", "m1"}:
        (
            split_table,
            train_idx,
            validation_idx,
        ) = read_fold_split(
            args.split_csv,
            train_df,
            args.fold_id,
        )

        validation_df = (
            train_df.iloc[validation_idx]
            .copy()
            .reset_index(drop=True)
        )

        prediction_df = external_df.copy().reset_index(drop=True)

        combined_other = pd.concat(
            [validation_df, prediction_df],
            ignore_index=True,
        )

        env_train, env_other, env_info = (
            base.build_env_matrix(
                train_df.iloc[train_idx].copy(),
                combined_other,
            )
        )

        env_validation = env_other[:len(validation_df)]
        env_prediction = env_other[len(validation_df):]

        prediction_memmap = base.TEST_MEMMAP
        prediction_shape = (n_test_hybrids, n_snps)

        prediction_snp_rows = prediction_df[
            "snp_row_index"
        ].to_numpy(dtype=np.int64)

        validation_role = "held_out_fold"
        prediction_role = "external_2022"

    else:
        (
            split_table,
            train_idx,
            validation_idx,
            target_idx,
        ) = read_env_split(
            args.split_csv,
            train_master,
            train_df,
            str(args.target_env),
            env_col,
            hybrid_col,
        )

        validation_df = (
            train_df.iloc[validation_idx]
            .copy()
            .reset_index(drop=True)
        )

        prediction_df = (
            train_df.iloc[target_idx]
            .copy()
            .reset_index(drop=True)
        )

        combined_other = pd.concat(
            [validation_df, prediction_df],
            ignore_index=True,
        )

        env_train, env_other, env_info = (
            base.build_env_matrix(
                train_df.iloc[train_idx].copy(),
                combined_other,
            )
        )

        env_validation = env_other[:len(validation_df)]
        env_prediction = env_other[len(validation_df):]

        prediction_memmap = base.TRAIN_MEMMAP
        prediction_shape = (n_train_hybrids, n_snps)

        prediction_snp_rows = snp_rows_all[target_idx]

        validation_role = "inner_validation"
        prediction_role = "target_environment"

    split_table.to_csv(
        args.output_dir / "scenario_split.csv",
        index=False,
    )

    y_mean = float(np.mean(y_all[train_idx]))
    y_std = float(np.std(y_all[train_idx]))

    if not math.isfinite(y_std) or y_std <= 0:
        y_std = 1.0

    environment_levels = sorted(
        set(train_df.iloc[train_idx][env_col].astype(str))
        | set(validation_df[env_col].astype(str))
        | set(prediction_df[env_col].astype(str))
    )

    env_to_id = {
        env: index
        for index, env in enumerate(environment_levels)
    }

    train_group_ids = (
        train_df.iloc[train_idx][env_col]
        .astype(str)
        .map(env_to_id)
        .to_numpy(dtype=np.int64)
    )

    validation_group_ids = (
        validation_df[env_col]
        .astype(str)
        .map(env_to_id)
        .to_numpy(dtype=np.int64)
    )

    prediction_group_ids = (
        prediction_df[env_col]
        .astype(str)
        .map(env_to_id)
        .to_numpy(dtype=np.int64)
    )

    # Read task-specific train-only Fast-EMMAX weights. No GWAS is recomputed here.
    weight_manifest_path = args.g_weight_path.parent / "fast_emmax_manifest.json"
    complete_path = args.g_weight_path.parent / "COMPLETE"
    if not complete_path.is_file() or not weight_manifest_path.is_file():
        raise FileNotFoundError(
            f"Incomplete Fast-EMMAX weight directory: {args.g_weight_path.parent}"
        )
    trainonly_gwas_audit = json.loads(weight_manifest_path.read_text(encoding="utf-8"))
    current_train_index_sha256 = hashlib.sha256(
        np.asarray(train_idx, dtype=np.int64).tobytes()
    ).hexdigest()
    recorded_train_index_sha256 = (
        trainonly_gwas_audit.get("task", {}).get("train_index_sha256")
    )
    if recorded_train_index_sha256 != current_train_index_sha256:
        raise RuntimeError(
            "Fast-EMMAX training rows do not match this neural task: "
            f"recorded={recorded_train_index_sha256}, current={current_train_index_sha256}"
        )
    g_weight, g_weight_info = base.load_gwas_weight(
        args.g_weight_path, n_snps, "G-main Fast-EMMAX", normalization="none"
    )
    gxe_weight, gxe_weight_info = base.load_gwas_weight(
        args.gxe_weight_path, n_snps, "GxE Fast-EMMAX", normalization="none"
    )
    snp_order_info = base.validate_gwas_snp_order(
        args.gwas_snp_index, base.SNP_INFO, n_snps
    )
    g_weight_info["fast_emmax_manifest"] = str(weight_manifest_path)
    gxe_weight_info["fast_emmax_manifest"] = str(weight_manifest_path)
    print(
        f"[PASS] Fast-EMMAX train index matched: {current_train_index_sha256}",
        flush=True,
    )

    (
        block_starts,
        block_ends,
        block_chrom_ids,
        block_info,
    ) = base.build_chromosome_blocks(
        base.SNP_INFO,
        n_snps=n_snps,
        block_size=args.block_size,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type != "cuda":
        raise RuntimeError("No GPU was allocated to this task")

    print(
        f"GPU: {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    use_amp = True
    pin_memory = True

    train_dataset = base.FullSNPDataset(
        base.TRAIN_MEMMAP,
        (n_train_hybrids, n_snps),
        snp_rows_all[train_idx],
        env_train,
        y_all[train_idx],
        snp_mean,
        snp_std,
        snp_median,
        env_group_ids=train_group_ids,
        snp_standardize=True,
    )

    validation_dataset = base.FullSNPDataset(
        base.TRAIN_MEMMAP,
        (n_train_hybrids, n_snps),
        snp_rows_all[validation_idx],
        env_validation,
        y_all[validation_idx],
        snp_mean,
        snp_std,
        snp_median,
        env_group_ids=validation_group_ids,
        snp_standardize=True,
    )

    prediction_y = None

    if (
        target_col in prediction_df.columns
        and prediction_df[target_col].notna().any()
    ):
        prediction_y = prediction_df[
            target_col
        ].to_numpy(dtype=np.float32)

    prediction_dataset = base.FullSNPDataset(
        prediction_memmap,
        prediction_shape,
        prediction_snp_rows,
        env_prediction,
        prediction_y,
        snp_mean,
        snp_std,
        snp_median,
        env_group_ids=prediction_group_ids,
        snp_standardize=True,
    )

    train_loader = base.create_loader(
        train_dataset,
        args.batch_size,
        args.samples_per_env,
        args.seed,
        args.num_workers,
        pin_memory,
        train=True,
    )

    validation_loader = base.create_loader(
        validation_dataset,
        args.batch_size,
        0,
        args.seed,
        args.num_workers,
        pin_memory,
        train=False,
    )

    prediction_loader = base.create_loader(
        prediction_dataset,
        args.batch_size,
        0,
        args.seed,
        args.num_workers,
        pin_memory,
        train=False,
    )

    base.set_seed(args.seed)

    model = build_model(
        base,
        args,
        n_snps=n_snps,
        env_dim=env_train.shape[1],
        g_weight=g_weight,
        gxe_weight=gxe_weight,
        block_starts=block_starts,
        block_ends=block_ends,
        block_chrom_ids=block_chrom_ids,
        n_chromosomes=block_info["n_chromosomes"],
        snp_mean=snp_mean,
        snp_std=snp_std,
        device=device,
    )

    print(
        "Trainable parameters="
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=use_amp
    )

    best_macro_pcc = -float("inf")
    best_epoch = 0
    bad_epochs = 0

    best_model_path = args.output_dir / (
        "model_full_data_final.pt" if args.full_data_refit
        else "model_best_macro_pcc.pt"
    )

    history: list[dict[str, Any]] = []

    validation_env_labels = validation_df[
        env_col
    ].astype(str).to_numpy()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        set_sampler_epoch(train_loader, epoch)

        (
            train_stats,
            train_true,
            train_prediction,
        ) = run_epoch(
            base,
            args,
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            train=True,
            y_mean=y_mean,
            y_std=y_std,
            use_amp=use_amp,
        )

        (
            validation_stats,
            validation_true,
            validation_prediction,
        ) = run_epoch(
            base,
            args,
            model=model,
            loader=validation_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            train=False,
            y_mean=y_mean,
            y_std=y_std,
            use_amp=use_amp,
        )

        train_metrics = base.regression_metrics(
            train_true,
            train_prediction,
        )

        validation_metrics = base.regression_metrics(
            validation_true,
            validation_prediction,
        )

        validation_epoch_df = pd.DataFrame({
            env_col: validation_env_labels,
            target_col: validation_true,
            "prediction": validation_prediction,
        })

        _, validation_group_summary = (
            base.grouped_regression_metrics(
                validation_epoch_df,
                target_col,
                "prediction",
                env_col,
            )
        )

        macro_pcc = float(
            validation_group_summary[
                "mean_pcc_across_groups"
            ]
        )

        macro_rmse = float(
            validation_group_summary[
                "mean_rmse_across_groups"
            ]
        )

        history_row = {
            "epoch": epoch,

            "train_pcc": train_metrics["pcc"],
            "train_rmse": train_metrics["rmse"],

            "validation_pcc": validation_metrics["pcc"],
            "validation_rmse": validation_metrics["rmse"],

            "validation_macro_pcc": macro_pcc,
            "validation_macro_rmse": macro_rmse,

            "train_loss": train_stats.get("loss"),
            "validation_loss": validation_stats.get("loss"),

            "elapsed_sec": time.time() - epoch_start,
        }

        history.append(history_row)

        pd.DataFrame(history).to_csv(
            args.output_dir / "training_history.csv",
            index=False,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train PCC={train_metrics['pcc']:.4f} "
            f"RMSE={train_metrics['rmse']:.4f} | "
            f"val PCC={validation_metrics['pcc']:.4f} "
            f"RMSE={validation_metrics['rmse']:.4f} | "
            f"MacroPCC={macro_pcc:.4f} "
            f"MacroRMSE={macro_rmse:.4f} | "
            f"time={history_row['elapsed_sec']:.1f}s",
            flush=True,
        )

        should_save = False
        if args.full_data_refit:
            best_macro_pcc = macro_pcc
            best_epoch = epoch
            bad_epochs = 0
            should_save = epoch == args.epochs
        elif math.isfinite(macro_pcc) and macro_pcc > best_macro_pcc:
            best_macro_pcc = macro_pcc
            best_epoch = epoch
            bad_epochs = 0
            should_save = True
        else:
            bad_epochs += 1

        if should_save:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_validation_macro_pcc": best_macro_pcc,
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "env_info": env_info,
                    "block_info": block_info,
                    "architecture": (
                        "V15-A_PCC150_LowReg_Rank005"
                    ),
                    "checkpoint_selection": (
                        "fixed final epoch; no validation selection"
                        if args.full_data_refit else "validation Macro PCC"
                    ),
                    "args": {
                        key: (
                            str(value)
                            if isinstance(value, Path)
                            else value
                        )
                        for key, value in vars(args).items()
                    },
                },
                best_model_path,
            )

            print(
                f"  Saved model checkpoint: "
                f"{best_model_path}",
                flush=True,
            )

        if (not args.full_data_refit) and bad_epochs >= args.patience:
            print(
                f"Early stopping at epoch {epoch}; "
                f"best epoch={best_epoch}; "
                f"best MacroPCC={best_macro_pcc:.6f}",
                flush=True,
            )
            break

    if best_epoch <= 0 or not best_model_path.exists():
        raise RuntimeError(
            "A valid Macro-PCC checkpoint was not saved"
        )

    checkpoint = torch.load(
        best_model_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    validation_result = base.predict_v13(
        model,
        validation_loader,
        device,
        y_mean,
        y_std,
        use_amp,
    )

    prediction_result = base.predict_v13(
        model,
        prediction_loader,
        device,
        y_mean,
        y_std,
        use_amp,
    )

    validation_output = add_prediction_columns(
        validation_df,
        validation_result,
    )

    prediction_output = add_prediction_columns(
        prediction_df,
        prediction_result,
    )

    validation_output["scenario"] = args.scenario
    validation_output["fold_id"] = args.fold_id

    prediction_output["scenario"] = args.scenario
    prediction_output["fold_id"] = args.fold_id

    if args.target_env is not None:
        validation_output["target_env"] = args.target_env
        prediction_output["target_env"] = args.target_env

    validation_prediction_path = (
        args.output_dir
        / "predictions_validation_best_macro_pcc.csv"
    )

    test_prediction_path = (
        args.output_dir
        / "predictions_test_best_macro_pcc.csv"
    )

    validation_output.to_csv(
        validation_prediction_path,
        index=False,
    )

    prediction_output.to_csv(
        test_prediction_path,
        index=False,
    )
    prediction_output.to_csv(
        args.output_dir / "predictions_test.csv",
        index=False,
    )

    (
        validation_pooled,
        validation_group_table,
        validation_group_summary,
    ) = evaluate_prediction(
        base,
        validation_output,
        target_col,
        env_col,
    )

    validation_group_table.to_csv(
        args.output_dir / "validation_group_metrics.csv",
        index=False,
    )

    test_pooled = None
    test_group_summary = None

    if (
        target_col in prediction_output.columns
        and prediction_output[target_col].notna().any()
    ):
        (
            test_pooled,
            test_group_table,
            test_group_summary,
        ) = evaluate_prediction(
            base,
            prediction_output,
            target_col,
            env_col,
        )

        test_group_table.to_csv(
            args.output_dir / "test_group_metrics.csv",
            index=False,
        )

    metrics = {
        "model": "V15-ConcatLinearFusion-FastEMMAX",
        "architecture": "G + Linear([GxE || Dominance || Heterozygosity]) -> one FusedCA -> chromosome-aware Block Transformer",
        "architecture_mode": args.architecture_mode,
        "fusion_mode": "concat_linear",
        "g_main_fusion_equation": "G + Linear([GxE || Dominance || Heterozygosity])",
        "fused_environment_cross_attention_count": 1,
        "fast_emmax_caveat": "legacy internal label only; the prior is a train-only fixed-environment marginal SNP scan without kinship/LMM and must not be called EMMAX in the manuscript",
        "gxe_branch_disabled": bool(args.architecture_mode == "no_gxe"),
        "g_main_branch_disabled": bool(args.architecture_mode == "no_g"),

        "scenario": args.scenario,
        "fold_id": int(args.fold_id),
        "target_env": args.target_env,

        "checkpoint_selection": (
            "fixed final epoch; no validation selection"
            if args.full_data_refit else "validation Macro PCC"
        ),
        "best_epoch": int(best_epoch),
        "best_validation_macro_pcc": float(
            best_macro_pcc
        ),

        "validation_role": validation_role,
        "test_role": prediction_role,

        "validation_metrics": validation_pooled,
        "validation_group_summary": validation_group_summary,

        "test_metrics": test_pooled,
        "test_group_summary": test_group_summary,

        "target_test_metrics": (
            test_pooled
            if args.scenario == "env"
            else None
        ),

        "target_test_group_summary": (
            test_group_summary
            if args.scenario == "env"
            else None
        ),

        "n_train_rows": int(len(train_idx)),
        "n_validation_rows": int(len(validation_idx)),
        "n_test_rows": int(len(prediction_df)),
        "full_data_refit": bool(args.full_data_refit),
        "performance_claim_excluded": (
            "training/diagnostic metrics from this refit are not generalization estimates"
            if args.full_data_refit else None
        ),

        "n_snps": int(n_snps),
        "n_tokens": int(len(block_starts)),

        "fixed_loss": {
            "Macro_PCC_loss_weight": args.pcc_loss_weight,
            "standardized_MSE_weight": args.rmse_weight,
            "within_environment_centered_MSE_weight": 0.0,
            "within_environment_rank_weight": 0.0,
            "gate_L2_weight": 0.0,
            "diagnostic_terms_still_reported": True,
            "samples_per_environment": 16,
        },

        "g_weight_info": g_weight_info,
        "gxe_weight_info": gxe_weight_info,
        "trainonly_gwas_audit": trainonly_gwas_audit,
        "snp_order_info": snp_order_info,
        "genotype_encoding_info": genotype_info,
        "block_info": block_info,
        "env_info": env_info,

        "elapsed_total_sec": float(
            time.time() - start_time
        ),

        "model_path": str(best_model_path),

        "validation_prediction_path": str(
            validation_prediction_path
        ),

        "test_prediction_path": str(
            test_prediction_path
        ),

        "args": {
            key: (
                str(value)
                if isinstance(value, Path)
                else value
            )
            for key, value in vars(args).items()
        },
    }

    (
        args.output_dir / "metrics.json"
    ).write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (
        args.output_dir / "env_preprocessing_info.json"
    ).write_text(
        json.dumps(
            env_info,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 90, flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Completed: {args.output_dir}", flush=True)
    print("=" * 90, flush=True)


if __name__ == "__main__":
    main()
