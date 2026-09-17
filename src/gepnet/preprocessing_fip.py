"""Fold-local preprocessing copied from the supplied FIP adapter.

Allele direction and SNP order are preserved. No validation or test observations
are used to fit imputation or normalization parameters.
"""
from __future__ import annotations
from typing import Any, Sequence
import numpy as np
import pandas as pd


def fit_genotype_preprocessor(matrix: np.ndarray, train_row_indices: np.ndarray) -> dict[str, Any]:
    train = np.asarray(matrix[train_row_indices], dtype=np.float32)
    finite = np.isfinite(train)
    observed = finite.sum(axis=0)
    sums = np.where(finite, train, 0.0).sum(axis=0, dtype=np.float64)
    means = np.divide(sums, observed, out=np.zeros(train.shape[1], dtype=np.float64), where=observed > 0).astype(np.float32)
    imputed = np.where(finite, train, means[None, :]).astype(np.float32)
    raw_std = imputed.std(axis=0, ddof=0).astype(np.float32)
    zero_variance = ~np.isfinite(raw_std) | (raw_std <= 1e-8)
    scales = raw_std.copy()
    scales[zero_variance] = 1.0
    return {"means": means, "scales": scales, "observed_training_counts": observed.astype(np.int64),
            "all_missing_snp_indices": np.flatnonzero(observed == 0).astype(np.int64),
            "zero_variance_snp_indices": np.flatnonzero(zero_variance).astype(np.int64),
            "train_row_indices": np.asarray(train_row_indices, dtype=np.int64), "fit_scope": "unique training materials only"}


def transform_genotype(matrix: np.ndarray, fitted: dict[str, Any]) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    means = np.asarray(fitted["means"], dtype=np.float32)
    scales = np.asarray(fitted["scales"], dtype=np.float32)
    filled = np.where(np.isfinite(values), values, means[None, :])
    transformed = (filled - means[None, :]) / scales[None, :]
    if not np.isfinite(transformed).all():
        raise ValueError("Non-finite genotype value after train-only preprocessing")
    return transformed.astype(np.float32, copy=False)


def fit_environment_preprocessor(environment_frame: pd.DataFrame, candidate_features: Sequence[str], train_environment_ids: Sequence[str]) -> dict[str, Any]:
    indexed = environment_frame.set_index("environment_id", drop=False)
    train_ids = list(dict.fromkeys(map(str, train_environment_ids)))
    missing_ids = sorted(set(train_ids) - set(indexed.index.astype(str)))
    if missing_ids:
        raise ValueError(f"Training environments lack feature rows: {missing_ids}")
    train = indexed.loc[train_ids, list(candidate_features)].apply(pd.to_numeric, errors="coerce")
    dropped_all_missing, dropped_zero_variance = [], []
    imputation_values, retained, filled_columns = {}, [], {}
    for column in candidate_features:
        values = train[column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            dropped_all_missing.append(column)
            continue
        imputation = float(np.median(values[finite]))
        filled = np.where(finite, values, imputation)
        if not np.isfinite(filled).all() or float(filled.std(ddof=0)) <= 1e-12:
            dropped_zero_variance.append(column)
            continue
        imputation_values[column] = imputation
        retained.append(column)
        filled_columns[column] = filled
    if not retained:
        raise ValueError("No environment feature remains after train-only checks")
    train_matrix = np.column_stack([filled_columns[column] for column in retained])
    means = train_matrix.mean(axis=0).astype(np.float32)
    scales = train_matrix.std(axis=0, ddof=0).astype(np.float32)
    if np.any(scales <= 0) or not np.isfinite(scales).all():
        raise RuntimeError("Retained environment features contain invalid train scales")
    return {"candidate_features": list(candidate_features), "retained_features": retained,
            "dropped_all_missing_features": dropped_all_missing, "dropped_zero_variance_features": dropped_zero_variance,
            "imputation_values": imputation_values, "means": means, "scales": scales,
            "train_environment_ids": train_ids, "fit_scope": "unique training environments only"}


def transform_environment(environment_frame: pd.DataFrame, fitted: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    frame = environment_frame.copy()
    columns = []
    for column in fitted["retained_features"]:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        columns.append(np.where(np.isfinite(values), values, float(fitted["imputation_values"][column])))
    matrix = np.column_stack(columns).astype(np.float32)
    matrix = (matrix - np.asarray(fitted["means"], dtype=np.float32)[None, :]) / np.asarray(fitted["scales"], dtype=np.float32)[None, :]
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite environment value after train-only preprocessing")
    return matrix, frame["environment_id"].astype(str).tolist()
