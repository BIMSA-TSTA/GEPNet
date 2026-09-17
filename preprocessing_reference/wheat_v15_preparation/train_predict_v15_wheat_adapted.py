#!/usr/bin/env python3
"""FIP wheat input adapter for the unmodified V15/V13 implementation.

The neural network, cross-attention, residual branches and losses are imported from
``train_predict_v15_cross_attention_pseudom3_refit.py``.  This file only provides
fold-local preprocessing, tensor datasets, chromosome blocks and a safe way to apply
the same V15 monkey-patches that the original V15 ``main()`` applies to its V13 base.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

FIP_ROOT = Path(__file__).resolve().parent.parent
if str(FIP_ROOT) not in sys.path:
    sys.path.insert(0, str(FIP_ROOT))

import train_predict_v15_cross_attention_pseudom3_refit as v15


base = v15.base


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_v15_patch(variant: str = "A") -> dict[str, Any]:
    variant = variant.upper()
    if variant != "A":
        raise ValueError("This FIP adapter is intentionally restricted to V15 variant A")
    if v15.CFG.variant != variant:
        v15.CFG = replace(v15.CFG, variant=variant)
    # These are the exact two assignments performed by the original V15 main().
    base.instantiate_model = v15.instantiate_model_v15
    base.run_epoch_v13 = v15.run_epoch_v15
    if base.instantiate_model is not v15.instantiate_model_v15:
        raise RuntimeError("V15 model factory patch did not take effect")
    if base.run_epoch_v13 is not v15.run_epoch_v15:
        raise RuntimeError("V15 run_epoch patch did not take effect")
    return dependency_audit()


def dependency_audit() -> dict[str, Any]:
    v15_path = Path(v15.__file__).resolve()
    base_path = Path(base.__file__).resolve()
    objects = {}
    for name in (
        "FullSNPDataset",
        "instantiate_model",
        "run_epoch_v13",
        "predict_v13",
    ):
        value = getattr(base, name)
        source_value = inspect.unwrap(value)
        objects[name] = {
            "accessible": True,
            "module": getattr(value, "__module__", None),
            "qualified_name": getattr(value, "__qualname__", None),
            "source_file": str(Path(inspect.getsourcefile(source_value)).resolve()),
        }
    return {
        "v15_module_path": str(v15_path),
        "v13_base_module_path": str(base_path),
        "v15_sha256": sha256_file(v15_path),
        "v13_sha256": sha256_file(base_path),
        "variant": v15.CFG.variant,
        "factory_is_v15_patch": base.instantiate_model is v15.instantiate_model_v15,
        "run_epoch_is_v15_patch": base.run_epoch_v13 is v15.run_epoch_v15,
        "objects": objects,
    }


def fit_genotype_preprocessor(
    matrix: np.ndarray, train_row_indices: np.ndarray
) -> dict[str, Any]:
    train = np.asarray(matrix[train_row_indices], dtype=np.float32)
    finite = np.isfinite(train)
    observed = finite.sum(axis=0)
    sums = np.where(finite, train, 0.0).sum(axis=0, dtype=np.float64)
    means = np.divide(
        sums,
        observed,
        out=np.zeros(train.shape[1], dtype=np.float64),
        where=observed > 0,
    ).astype(np.float32)
    imputed = np.where(finite, train, means[None, :]).astype(np.float32)
    raw_std = imputed.std(axis=0, ddof=0).astype(np.float32)
    zero_variance = ~np.isfinite(raw_std) | (raw_std <= 1e-8)
    scales = raw_std.copy()
    scales[zero_variance] = 1.0
    return {
        "means": means,
        "scales": scales,
        "observed_training_counts": observed.astype(np.int64),
        "all_missing_snp_indices": np.flatnonzero(observed == 0).astype(np.int64),
        "zero_variance_snp_indices": np.flatnonzero(zero_variance).astype(np.int64),
        "train_row_indices": np.asarray(train_row_indices, dtype=np.int64),
        "fit_scope": "unique training materials only",
    }


def transform_genotype(matrix: np.ndarray, fitted: dict[str, Any]) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    means = np.asarray(fitted["means"], dtype=np.float32)
    scales = np.asarray(fitted["scales"], dtype=np.float32)
    filled = np.where(np.isfinite(values), values, means[None, :])
    transformed = (filled - means[None, :]) / scales[None, :]
    if not np.isfinite(transformed).all():
        raise ValueError("Non-finite genotype value after train-only preprocessing")
    return transformed.astype(np.float32, copy=False)


def fit_environment_preprocessor(
    environment_frame: pd.DataFrame,
    candidate_features: Sequence[str],
    train_environment_ids: Sequence[str],
) -> dict[str, Any]:
    indexed = environment_frame.set_index("environment_id", drop=False)
    train_ids = list(dict.fromkeys(map(str, train_environment_ids)))
    missing_ids = sorted(set(train_ids) - set(indexed.index.astype(str)))
    if missing_ids:
        raise ValueError(f"Training environments lack feature rows: {missing_ids}")
    train = indexed.loc[train_ids, list(candidate_features)].apply(
        pd.to_numeric, errors="coerce"
    )
    dropped_all_missing: list[str] = []
    dropped_zero_variance: list[str] = []
    imputation_values: dict[str, float] = {}
    retained: list[str] = []
    filled_columns: dict[str, np.ndarray] = {}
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
    return {
        "candidate_features": list(candidate_features),
        "retained_features": retained,
        "dropped_all_missing_features": dropped_all_missing,
        "dropped_zero_variance_features": dropped_zero_variance,
        "imputation_values": imputation_values,
        "means": means,
        "scales": scales,
        "train_environment_ids": train_ids,
        "fit_scope": "unique training environments only",
    }


def transform_environment(
    environment_frame: pd.DataFrame, fitted: dict[str, Any]
) -> tuple[np.ndarray, list[str]]:
    frame = environment_frame.copy()
    retained = list(fitted["retained_features"])
    columns: list[np.ndarray] = []
    for column in retained:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        fill = float(fitted["imputation_values"][column])
        columns.append(np.where(np.isfinite(values), values, fill))
    matrix = np.column_stack(columns).astype(np.float32)
    matrix = (
        matrix - np.asarray(fitted["means"], dtype=np.float32)[None, :]
    ) / np.asarray(fitted["scales"], dtype=np.float32)[None, :]
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite environment value after train-only preprocessing")
    return matrix, frame["environment_id"].astype(str).tolist()


def build_chromosome_blocks(
    snp_index: pd.DataFrame, n_snps: int, block_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    selected = snp_index.iloc[:n_snps].copy()
    if len(selected) != n_snps:
        raise ValueError("SNP index is shorter than requested n_snps")
    labels = selected["chromosome_block"].astype(str).tolist()
    chromosome_order = list(dict.fromkeys(labels))
    chromosome_to_id = {label: index for index, label in enumerate(chromosome_order)}
    starts: list[int] = []
    ends: list[int] = []
    chromosome_ids: list[int] = []
    run_start = 0
    while run_start < n_snps:
        label = labels[run_start]
        run_end = run_start + 1
        while run_end < n_snps and labels[run_end] == label:
            run_end += 1
        for start in range(run_start, run_end, block_size):
            starts.append(start)
            ends.append(min(start + block_size, run_end))
            chromosome_ids.append(chromosome_to_id[label])
        run_start = run_end
    info = {
        "n_blocks": len(starts),
        "n_chromosomes": len(chromosome_order),
        "chromosome_order": chromosome_order,
        "block_size": block_size,
        "block_starts": starts,
        "block_ends": ends,
        "block_chromosome_ids": chromosome_ids,
    }
    return (
        np.asarray(starts, dtype=np.int64),
        np.asarray(ends, dtype=np.int64),
        np.asarray(chromosome_ids, dtype=np.int64),
        info,
    )


def model_namespace(
    block_size: int = 64,
    d_model: int = 32,
    n_heads: int = 4,
    n_layers: int = 1,
    dropout: float = 0.05,
) -> Namespace:
    return Namespace(
        no_snp_standardize=False,
        block_size=block_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
        base_gxe_scale=0.49,
        gate_delta=0.10,
        resolved_dominance_mode="hard",
        dominance_init_scale=0.05,
        dominance_max_scale=0.25,
        heterozygosity_init_scale=0.05,
        heterozygosity_max_scale=0.25,
        disable_dominance=False,
        disable_heterozygosity=False,
        use_film=False,
        film_gamma_scale=0.10,
        film_beta_scale=0.10,
    )


def instantiate_wheat_v15(
    args: Namespace,
    n_snps: int,
    env_dim: int,
    block_starts: np.ndarray,
    block_ends: np.ndarray,
    block_chromosome_ids: np.ndarray,
    n_chromosomes: int,
    snp_mean: np.ndarray,
    snp_std: np.ndarray,
    device: torch.device,
    g_weight: np.ndarray | None = None,
    gxe_weight: np.ndarray | None = None,
) -> torch.nn.Module:
    apply_v15_patch("A")
    if g_weight is None:
        g_weight = np.ones(n_snps, dtype=np.float32)
    if gxe_weight is None:
        gxe_weight = np.ones(n_snps, dtype=np.float32)
    g_weight = np.asarray(g_weight, dtype=np.float32)
    gxe_weight = np.asarray(gxe_weight, dtype=np.float32)
    if g_weight.shape != (n_snps,):
        raise ValueError(f"g_weight shape mismatch: {g_weight.shape} != {(n_snps,)}")
    if gxe_weight.shape != (n_snps,):
        raise ValueError(f"gxe_weight shape mismatch: {gxe_weight.shape} != {(n_snps,)}")
    if not np.isfinite(g_weight).all() or not np.isfinite(gxe_weight).all():
        raise ValueError("G/GxE SNP weights contain NaN/Inf")
    model = base.instantiate_model(
        args,
        n_snps,
        env_dim,
        g_weight,
        gxe_weight,
        block_starts,
        block_ends,
        block_chromosome_ids,
        n_chromosomes,
        snp_mean,
        snp_std,
        device,
    )
    if not isinstance(model, v15.V15CrossAttentionTransformer):
        raise TypeError(f"Factory returned non-V15 model: {type(model)!r}")
    if getattr(model, "v15_variant", None) != "A":
        raise RuntimeError("Factory did not create V15 variant A")
    if getattr(model, "branch_cross_attention", None) is None:
        raise RuntimeError("V15-A branch cross-attention is missing")
    return model


class WheatV15Dataset(Dataset):
    def __init__(
        self,
        snp_x: np.ndarray,
        env_x: np.ndarray,
        y: np.ndarray,
        env_group_ids: np.ndarray,
    ) -> None:
        if not (len(snp_x) == len(env_x) == len(y) == len(env_group_ids)):
            raise ValueError("Dataset arrays have inconsistent row counts")
        self.snp_x = np.asarray(snp_x, dtype=np.float32)
        self.env_x = np.asarray(env_x, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)
        self.env_group_ids = np.asarray(env_group_ids, dtype=np.int64)
        if not np.isfinite(self.snp_x).all() or not np.isfinite(self.env_x).all():
            raise ValueError("Dataset inputs contain NaN/Inf")
        if not np.isfinite(self.y).all():
            raise ValueError("Dataset targets contain NaN/Inf")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(self.snp_x[index]),
            torch.from_numpy(self.env_x[index]),
            torch.tensor(self.y[index], dtype=torch.float32),
            torch.tensor(self.env_group_ids[index], dtype=torch.long),
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit the real V15/V13 dependency patch without training"
    )
    parser.add_argument("--variant", choices=("A",), default="A")
    args = parser.parse_args()
    print(json.dumps(apply_v15_patch(args.variant), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
