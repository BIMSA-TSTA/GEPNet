#!/usr/bin/env python3
"""Shared locked contracts for the G2F FT Fig. 5 v38 workflow."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REVISION = "2026-09-11-g2f-ft-fig5-explainable-background128-v38"
TASK = "g2f_ft"
ANALYSIS = "gradshap_top1_snp_factor_hssi_global_label_top1_stable99_v25"
EXPECTED_RECORDS = 16_200
EXPECTED_MATERIALS = 2_311
EXPECTED_ENVIRONMENTS = 24
EXPECTED_FACTORS = 34
EXPECTED_SNPS = 427_478
BACKGROUND_N = 128
SEED = 3407
QUADRATURE_POINTS = 25
SHAP_NSAMPLES = 200


def snp_alias(snp_index: int) -> str:
    return f"SNP{int(snp_index) + 1:06d}"


def base_dir(root: Path) -> Path:
    return root / "results/g2f_ft"


def hss_dir(root: Path) -> Path:
    return base_dir(root) / ANALYSIS


def output_dir(root: Path) -> Path:
    return base_dir(root) / "fig5_explainable_background128_v38"


def selection_path(root: Path) -> Path:
    return root / "config/G2F_FIG5_CANDIDATE_GALLERY_V38.csv"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def load_selection(root: Path, explicit: Path | None = None) -> pd.DataFrame:
    path = explicit or selection_path(root)
    path = path if path.is_absolute() else root / path
    table = pd.read_csv(path, low_memory=False, keep_default_na=False)
    required = {
        "analysis", "panel_order", "snp_index", "snp_alias", "chrom", "pos",
        "environment_factor", "environment_factor_index", "gene_id", "gene_symbol",
        "function", "gene_relation", "distance_bp", "shap_rank", "hss_strength_rank",
        "selection_material_mean_abs_ih", "selection_material_mean_signed_ih",
        "selection_bootstrap_frequency", "selection_empirical_p", "evidence_level",
        "evidence_ref", "evidence_summary", "selection_rule",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"selection table lacks columns: {sorted(missing)}")
    table["panel_order"] = pd.to_numeric(table["panel_order"], errors="raise").astype(int)
    table["snp_index"] = pd.to_numeric(table["snp_index"], errors="raise").astype(int)
    first = table.loc[table["analysis"].eq("first_order_shap")].sort_values("panel_order")
    gxe = table.loc[table["analysis"].eq("gxe_ih")].sort_values("panel_order")
    if first["panel_order"].tolist() != [1, 2, 3, 4]:
        raise ValueError("first-order configuration must contain panel orders 1-4")
    if gxe["panel_order"].tolist() != list(range(1, 11)):
        raise ValueError("GxE configuration must contain panel orders 1-10")
    for row in table.itertuples(index=False):
        if str(row.snp_alias) != snp_alias(int(row.snp_index)):
            raise ValueError(f"alias/index mismatch: {row.snp_alias} vs {row.snp_index}")
    if first["snp_index"].duplicated().any() or gxe["snp_index"].duplicated().any():
        raise ValueError("selected SNPs must be unique within each analysis")
    return table


def validate_gxe_against_hss(root: Path, selection: pd.DataFrame) -> pd.DataFrame:
    path = hss_dir(root) / "HSSI_candidates.csv"
    candidates = pd.read_csv(path, low_memory=False)
    required = {
        "snp_index", "environment_factor_index", "environment_factor",
        "material_mean_abs_ih", "material_mean_signed_ih", "bootstrap_frequency",
        "global_label_permutation_p", "pass_all",
    }
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"strict-HSS table lacks columns: {sorted(missing)}")
    strict = candidates.loc[truthy(candidates["pass_all"])].copy()
    rows: list[dict[str, Any]] = []
    for cfg in selection.loc[selection["analysis"].eq("gxe_ih")].itertuples(index=False):
        hit = strict.loc[
            strict["snp_index"].astype(int).eq(int(cfg.snp_index))
            & strict["environment_factor"].astype(str).eq(str(cfg.environment_factor))
        ]
        if len(hit) != 1:
            raise ValueError(
                f"expected one locked strict-HSS row for {cfg.snp_alias} × "
                f"{cfg.environment_factor}; found {len(hit)}"
            )
        old = hit.iloc[0]
        checks = {
            "environment_factor_index": int(old["environment_factor_index"]),
            "selection_material_mean_abs_ih": float(old["material_mean_abs_ih"]),
            "selection_material_mean_signed_ih": float(old["material_mean_signed_ih"]),
            "selection_bootstrap_frequency": float(old["bootstrap_frequency"]),
            "selection_empirical_p": float(old["global_label_permutation_p"]),
        }
        if int(cfg.environment_factor_index) != checks["environment_factor_index"]:
            raise ValueError(f"environment factor index changed for {cfg.snp_alias}")
        for name in (
            "selection_material_mean_abs_ih", "selection_material_mean_signed_ih",
            "selection_bootstrap_frequency", "selection_empirical_p",
        ):
            if not np.isclose(float(getattr(cfg, name)), checks[name], rtol=1e-6, atol=1e-12):
                raise ValueError(f"locked HSS metric changed for {cfg.snp_alias}: {name}")
        rows.append({**cfg._asdict(), **checks})
    return pd.DataFrame(rows).sort_values("panel_order", kind="stable").reset_index(drop=True)


def load_backgrounds(
    root: Path, ctx: dict[str, Any], frame: pd.DataFrame,
    background_n: int = BACKGROUND_N, seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    from attribution_common import iter_sample_batches, representative_genotype_indices

    representatives, _ = representative_genotype_indices(frame)
    if int(background_n) > len(representatives):
        raise ValueError("requested background exceeds number of unique materials")
    indices = np.sort(
        np.random.default_rng(int(seed)).choice(
            representatives, size=int(background_n), replace=False,
        )
    ).astype(np.int64)
    pieces: list[np.ndarray] = []
    seen: list[np.ndarray] = []
    for batch in iter_sample_batches(
        TASK, root, indices, batch_size=min(16, len(indices)),
        res_dir=base_dir(root), ctx=ctx,
    ):
        pieces.append(batch["x_std"].detach().cpu().numpy().astype(np.float32))
        seen.append(np.asarray(batch["sample_idx"], dtype=np.int64))
    if not np.array_equal(np.concatenate(seen), indices):
        raise RuntimeError("background sample ordering changed")
    metadata = frame.iloc[indices].copy().reset_index(drop=True)
    metadata.insert(0, "background_order", np.arange(len(indices), dtype=int))
    metadata.insert(1, "sample_index", indices)
    return np.concatenate(pieces), indices, metadata


def recover_dosage(
    x_std: torch.Tensor, missing_mask: torch.Tensor | None,
    snp_indices: np.ndarray, snp_mean: np.ndarray, snp_std: np.ndarray,
) -> np.ndarray:
    import torch

    selected = torch.as_tensor(snp_indices, dtype=torch.long, device=x_std.device)
    standardized = torch.index_select(x_std, 1, selected).detach().cpu().numpy().astype(float)
    raw = standardized * snp_std[snp_indices][None, :] + snp_mean[snp_indices][None, :]
    rounded = np.rint(raw)
    missing = np.zeros_like(rounded, dtype=bool)
    if missing_mask is not None:
        missing = torch.index_select(
            missing_mask, 1, selected,
        ).detach().cpu().numpy().astype(bool)
    error = np.abs(raw[~missing] - rounded[~missing])
    if len(error) and float(error.max()) > 1.0e-3:
        raise RuntimeError(f"standardized genotype failed 0/1/2 recovery: {error.max()}")
    dosage = np.clip(rounded, 0, 2).astype(np.int8)
    dosage[missing] = -1
    return dosage


def integrated_hessians_background(
    model: torch.nn.Module,
    x_std: torch.Tensor,
    env_x: torch.Tensor,
    baseline_std: torch.Tensor,
    select_idx: np.ndarray,
    env_ref: np.ndarray,
    *,
    factor_indices: np.ndarray,
    n_quad: int,
    missing_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Return batch × selected-SNP × selected-factor paper-defined signed IH."""
    import torch
    from attribution_common import (
        _clear_attribution_missing_mask,
        _set_attribution_missing_mask,
        gauss_legendre,
        higher_order_sdpa_context,
    )

    model.eval()
    if x_std.shape != baseline_std.shape:
        raise ValueError("foreground and background genotype tensors must have equal shape")
    base = baseline_std.detach()
    if missing_mask is not None:
        base = torch.where(missing_mask, x_std.detach(), base)
    delta_x = x_std.detach() - base
    selected_np = np.asarray(select_idx, dtype=np.int64)
    selected = torch.as_tensor(selected_np, dtype=torch.long, device=x_std.device)
    factors = np.asarray(factor_indices, dtype=np.int64)
    ref = torch.as_tensor(np.asarray(env_ref, dtype=np.float32), device=x_std.device)
    ref = ref.reshape(1, -1).expand(len(x_std), -1)
    delta_env = env_x.detach() - ref
    nodes, weights = gauss_legendre(int(n_quad))
    ones = torch.ones(len(x_std), device=x_std.device)
    acc = torch.zeros(
        len(x_std), len(selected_np), len(factors), device=x_std.device,
    )
    _set_attribution_missing_mask(model, missing_mask)
    try:
        with higher_order_sdpa_context():
            for q_value, gl_weight in zip(nodes, weights):
                q = float(q_value)
                ih_weight = float(gl_weight) * q * (-np.log(q))
                full_path = (base + q * delta_x).detach()
                selected_path = full_path[:, selected].clone().requires_grad_(True)
                x_q = full_path.clone()
                x_q[:, selected] = selected_path
                env_q = (ref + q * delta_env).clone().requires_grad_(True)
                prediction, _ = model(x_q, env_q)
                grad_env = torch.autograd.grad(
                    prediction, env_q, grad_outputs=ones, create_graph=True,
                )[0]
                pieces = []
                for factor in factors.tolist():
                    component = grad_env[:, factor] * delta_env[:, factor]
                    pieces.append(torch.autograd.grad(
                        component, selected_path, grad_outputs=ones,
                        retain_graph=True,
                    )[0])
                mixed = torch.stack(pieces, dim=-1)
                acc += ih_weight * mixed
        return delta_x[:, selected].unsqueeze(-1) * acc
    finally:
        _clear_attribution_missing_mask(model)


def material_balanced_summary(
    frame: pd.DataFrame, values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    material_ids = frame["cluster_id"].astype(str).to_numpy()
    unique_materials = pd.unique(material_ids)
    signed = np.zeros((len(unique_materials), values.shape[1]), dtype=float)
    absolute = np.zeros_like(signed)
    for position, material in enumerate(unique_materials):
        take = material_ids == material
        signed[position] = np.mean(values[take], axis=0)
        absolute[position] = np.mean(np.abs(values[take]), axis=0)
    return absolute.mean(axis=0), signed.mean(axis=0)
