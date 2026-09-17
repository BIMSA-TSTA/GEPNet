#!/usr/bin/env python3
"""Record-context SNP x numeric-environment-factor Integrated Hessians.

Every phenotype record is evaluated at its observed genotype and observed
environment vector.  Contributions are accumulated within genotype/material
and then averaged with equal material weight.  The environment-factor axis is
never collapsed into an environment-ID directional derivative.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from attribution_common import (
    SEED, _clear_attribution_missing_mask, _missing_aware_baseline,
    _set_attribution_missing_mask, fig5_root, gauss_legendre,
    higher_order_sdpa_context, iter_sample_batches, json_safe, load_model,
    load_samples_frame, results_dir, snp_info_path, write_json,
)


def integrated_hessians_snp_factors(
    model: torch.nn.Module,
    x_std: torch.Tensor,
    env_x: torch.Tensor,
    select_idx: np.ndarray,
    env_ref: np.ndarray,
    snp_mean: np.ndarray,
    snp_std: np.ndarray,
    *,
    n_quad: int = 25,
    baseline_raw: float = 0.0,
    missing_mask: torch.Tensor | None = None,
    factor_indices: np.ndarray | None = None,
    factor_vjp_chunk: int = 4,
) -> torch.Tensor:
    """Return ``batch x selected_SNP x selected_environment_feature`` IH.

    Several environment-factor vector-Jacobian products are evaluated in one
    batched autograd call. This is algebraically identical to looping over the
    factors, but is substantially faster on the production lattice.
    """
    model.eval()
    batch = int(x_std.shape[0])
    sel_np = np.asarray(select_idx, dtype=np.int64)
    sel = torch.as_tensor(sel_np, device=x_std.device)
    base = _missing_aware_baseline(
        x_std, snp_mean, snp_std, baseline_raw, missing_mask,
    )
    delta_x = x_std.detach() - base
    ref = torch.as_tensor(np.asarray(env_ref, dtype=np.float32), device=x_std.device)
    ref = ref.reshape(1, -1).expand(batch, -1)
    delta_env = env_x.detach() - ref
    n_env_features = int(env_x.shape[1])
    factors = (
        np.arange(n_env_features, dtype=np.int64)
        if factor_indices is None else np.asarray(factor_indices, dtype=np.int64)
    )
    if factors.ndim != 1 or len(factors) == 0 or len(np.unique(factors)) != len(factors):
        raise ValueError("factor_indices must be a nonempty unique 1-D sequence")
    if factors.min() < 0 or factors.max() >= n_env_features:
        raise IndexError("factor index outside the model environment dimension")
    nodes, weights = gauss_legendre(n_quad)
    ones = torch.ones(batch, device=x_std.device)
    acc = torch.zeros(batch, len(sel_np), len(factors), device=x_std.device)
    _set_attribution_missing_mask(model, missing_mask)
    try:
        with higher_order_sdpa_context():
            for q_value, gl_weight in zip(nodes, weights):
                q = float(q_value)
                ih_weight = float(gl_weight) * q * (-np.log(q))
                full_path = (base + q * delta_x).detach()
                selected = full_path[:, sel].clone().requires_grad_(True)
                x_q = full_path.clone()
                x_q[:, sel] = selected
                env_q = (ref + q * delta_env).clone().requires_grad_(True)
                prediction, _ = model(x_q, env_q)
                grad_env = torch.autograd.grad(
                    prediction, env_q, grad_outputs=ones, create_graph=True,
                )[0]
                for start in range(0, len(factors), int(factor_vjp_chunk)):
                    chosen = factors[start:start + int(factor_vjp_chunk)]
                    basis = torch.zeros(
                        len(chosen), batch, n_env_features,
                        device=x_std.device, dtype=grad_env.dtype,
                    )
                    for local, factor in enumerate(chosen.tolist()):
                        basis[local, :, factor] = delta_env[:, factor]
                    try:
                        mixed = torch.autograd.grad(
                            grad_env, selected, grad_outputs=basis,
                            retain_graph=True, is_grads_batched=True,
                        )[0]
                        # vectorized-VJP x batch x SNP -> batch x SNP x vectorized-VJP
                        mixed = mixed.permute(1, 2, 0)
                    except (RuntimeError, TypeError) as exc:
                        # CUDA OOM must be visible to the caller so the v14
                        # production wrapper can retry with a smaller batch.
                        # Treating OOM as a backend-vmap failure leaves the
                        # allocator in a bad state and can hide the real cause.
                        if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
                            raise
                        # Fail-safe for a backend without batched higher-order VJP.
                        pieces = []
                        for factor in chosen.tolist():
                            component = grad_env[:, factor] * delta_env[:, factor]
                            pieces.append(torch.autograd.grad(
                                component, selected, grad_outputs=ones,
                                retain_graph=True,
                            )[0])
                        mixed = torch.stack(pieces, dim=-1)
                    acc[:, :, start:start + len(chosen)] += ih_weight * mixed
            return delta_x[:, sel].unsqueeze(-1) * acc
    finally:
        _clear_attribution_missing_mask(model)


def top100_indices(res: Path) -> np.ndarray:
    path = res / "top100_GradientSHAP.csv"
    if not path.is_file():
        raise FileNotFoundError(f"run shap_gradient_attribution.py first: {path}")
    table = pd.read_csv(path, low_memory=False)
    values = table["snp_index"].to_numpy(dtype=np.int64)
    if len(values) != 100 or len(np.unique(values)) != 100:
        raise ValueError("top100_GradientSHAP.csv must contain 100 unique SNP indices")
    return values


def compute_material_factor_ih(
    task: str,
    root: Path,
    res: Path,
    select_idx: np.ndarray,
    *,
    n_quad: int,
    batch_size: int,
    save: bool,
    output_name: str,
    factor_indices: np.ndarray | None = None,
    factor_vjp_chunk: int = 4,
    empty_cache_interval: int = 1,
    record_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    ctx = load_model(task, root, res, smooth_dominance=True)
    full_frame = load_samples_frame(task, root, res).reset_index(drop=True)
    if not full_frame["partition"].astype(str).eq("full_train").all():
        raise ValueError("factor IH requires all-data full_train samples")
    if record_indices is None:
        all_indices = np.arange(len(full_frame), dtype=np.int64)
    else:
        all_indices = np.asarray(record_indices, dtype=np.int64)
        if all_indices.ndim != 1 or len(all_indices) == 0:
            raise ValueError("record_indices must be a nonempty 1-D sequence")
        if len(np.unique(all_indices)) != len(all_indices):
            raise ValueError("record_indices must not contain duplicates")
        if all_indices.min() < 0 or all_indices.max() >= len(full_frame):
            raise IndexError("record_indices outside samples.csv")
    selected_frame = full_frame.iloc[all_indices]
    cluster_values = selected_frame["cluster_id"].astype(str).to_numpy()
    cluster_ids = np.asarray(sorted(set(cluster_values.tolist())), dtype="U")
    cluster_lookup = {value: i for i, value in enumerate(cluster_ids.tolist())}
    selected_cluster_rows = np.asarray(
        [cluster_lookup[value] for value in cluster_values], dtype=np.int64,
    )
    cluster_row_lookup = np.full(len(full_frame), -1, dtype=np.int64)
    cluster_row_lookup[all_indices] = selected_cluster_rows
    counts = np.bincount(selected_cluster_rows, minlength=len(cluster_ids)).astype(np.int64)
    computed_factor_indices = (
        np.arange(len(ctx["env_feature_names"]), dtype=np.int64)
        if factor_indices is None else np.asarray(factor_indices, dtype=np.int64)
    )
    n_factors = len(computed_factor_indices)
    sum_abs = np.zeros((len(cluster_ids), len(select_idx), n_factors), dtype=np.float64)
    sum_signed = np.zeros_like(sum_abs)
    seen = np.zeros(len(cluster_ids), dtype=np.int64)
    env_ref = np.asarray(ctx["assembly"]["env_ref"], dtype=np.float32)
    missing_seen = 0
    batch_number = 0
    processed_records = 0
    for batch in iter_sample_batches(
        task, root, all_indices, batch_size=batch_size, res_dir=res, ctx=ctx,
    ):
        values = integrated_hessians_snp_factors(
            ctx["model"], batch["x_std"], batch["env"], select_idx,
            env_ref, ctx["snp_mean"], ctx["snp_std"], n_quad=n_quad,
            missing_mask=batch["missing_mask"],
            factor_indices=computed_factor_indices,
            factor_vjp_chunk=factor_vjp_chunk,
        ).detach().cpu().numpy().astype(np.float64)
        rows = cluster_row_lookup[batch["sample_idx"]]
        if (rows < 0).any():
            raise RuntimeError("factor IH batch contains a record outside record_indices")
        np.add.at(sum_signed, rows, values)
        np.add.at(sum_abs, rows, np.abs(values))
        np.add.at(seen, rows, 1)
        if batch["missing_mask"] is not None:
            missing_seen += int(batch["missing_mask"].sum().item())
        processed_records += int(len(batch["sample_idx"]))
        print(f"factor IH {task}: {processed_records}/{len(all_indices)}", flush=True)
        batch_number += 1
        if (
            torch.cuda.is_available()
            and int(empty_cache_interval) > 0
            and batch_number % int(empty_cache_interval) == 0
        ):
            torch.cuda.empty_cache()
    if not np.array_equal(seen, counts):
        raise RuntimeError("factor IH material record counts do not match samples.csv")
    material_abs = (sum_abs / counts[:, None, None]).astype(np.float32)
    material_signed = (sum_signed / counts[:, None, None]).astype(np.float32)
    mean_abs = material_abs.mean(axis=0)
    mean_signed = material_signed.mean(axis=0)
    output_path = res / output_name
    if save:
        np.savez_compressed(
            output_path,
            material_abs_ih=material_abs,
            material_signed_ih=material_signed,
            material_ids=cluster_ids,
            material_record_counts=counts,
            select_idx=np.asarray(select_idx, dtype=np.int64),
            environment_feature_names=np.asarray(
                [ctx["env_feature_names"][i] for i in computed_factor_indices], dtype="U",
            ),
            computed_model_factor_indices=computed_factor_indices,
            hss_feature_indices=np.asarray([
                np.flatnonzero(computed_factor_indices == i)[0]
                for i in ctx["hss_env_feature_indices"]
                if np.any(computed_factor_indices == i)
            ], dtype=np.int64),
            n_records=int(len(all_indices)),
            quadrature_points=int(n_quad),
        )
    return {
        "material_abs": material_abs,
        "material_signed": material_signed,
        "material_ids": cluster_ids,
        "material_record_counts": counts,
        "mean_abs": mean_abs,
        "mean_signed": mean_signed,
        "select_idx": np.asarray(select_idx, dtype=np.int64),
        "feature_names": [ctx["env_feature_names"][i] for i in computed_factor_indices],
        "computed_model_factor_indices": computed_factor_indices,
        "hss_feature_indices": np.asarray([
            np.flatnonzero(computed_factor_indices == i)[0]
            for i in ctx["hss_env_feature_indices"]
            if np.any(computed_factor_indices == i)
        ], dtype=np.int64),
        "n_records": int(len(all_indices)),
        "n_total_available_records": int(len(full_frame)),
        "record_subset_used": bool(record_indices is not None),
        "n_materials": int(len(cluster_ids)),
        "missing_genotype_cells_seen": int(missing_seen),
        "path": output_path if save else None,
        "ctx": ctx,
    }


def write_observed_outputs(result: dict[str, Any], res: Path) -> dict[str, Any]:
    ctx = result["ctx"]
    snp_info = pd.read_csv(snp_info_path(ctx["assembly"]), low_memory=False).reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    hss_set = set(result["hss_feature_indices"].astype(int).tolist())
    for snp_position, snp_index in enumerate(result["select_idx"]):
        meta = snp_info.iloc[int(snp_index)].to_dict()
        for factor, name in enumerate(result["feature_names"]):
            rows.append({
                "snp_position": snp_position,
                "snp_index": int(snp_index),
                **meta,
                "environment_factor_index": factor,
                "environment_factor": name,
                "primary_hss_factor": factor in hss_set,
                "material_mean_abs_ih": float(result["mean_abs"][snp_position, factor]),
                "material_mean_signed_ih": float(result["mean_signed"][snp_position, factor]),
            })
    long = pd.DataFrame(rows)
    long.to_csv(res / "factor_IH_all_cells_observed.csv", index=False)
    primary = result["mean_abs"][:, result["hss_feature_indices"]]
    snp_strength = primary.mean(axis=1)
    top50_positions = np.argsort(-snp_strength, kind="stable")[:50]
    heatmap = pd.DataFrame(
        result["mean_signed"][top50_positions][:, result["hss_feature_indices"]],
        columns=[result["feature_names"][i] for i in result["hss_feature_indices"]],
    )
    heatmap.insert(0, "mean_abs_ih_across_primary_factors", snp_strength[top50_positions])
    heatmap.insert(0, "snp_index", result["select_idx"][top50_positions])
    heatmap.to_csv(res / "factor_IH_heatmap_top50_signed.csv", index=False)
    payload = {
        "task": ctx["task"],
        "method": "factor-resolved Integrated Hessians",
        "formula": "Delta_snp_i * Delta_env_j * integral q*(-log q)*d2f/(dSNP_i dENV_j) dq",
        "aggregation": "all records -> within-material mean -> equal mean across materials",
        "n_records": result["n_records"],
        "n_materials": result["n_materials"],
        "n_snps": int(len(result["select_idx"])),
        "model_environment_feature_count": len(result["feature_names"]),
        "primary_hss_feature_count": int(len(result["hss_feature_indices"])),
        "model_environment_features": result["feature_names"],
        "primary_hss_environment_features": [
            result["feature_names"][i] for i in result["hss_feature_indices"]
        ],
        "excluded_from_primary_hss": [
            name for i, name in enumerate(result["feature_names"]) if i not in set(result["hss_feature_indices"])
        ],
        "quadrature_points": int(np.load(result["path"], allow_pickle=False)["quadrature_points"]),
        "environment_ID_is_not_the_interaction_axis": True,
        "outputs": {
            "material_tensor": str(result["path"].resolve()),
            "all_cells": str((res / "factor_IH_all_cells_observed.csv").resolve()),
            "top50_heatmap": str((res / "factor_IH_heatmap_top50_signed.csv").resolve()),
        },
    }
    write_json(res / "factor_IH_audit.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--task", choices=("fip_hgr",), required=True)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--quadrature-points", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--factor-vjp-chunk", type=int, default=4)
    args = parser.parse_args()
    if not 25 <= int(args.quadrature_points) <= 50:
        raise ValueError("production factor IH requires 25-50 quadrature points")
    root = (args.root or fig5_root()).resolve()
    res = (args.results_dir or results_dir(args.task, root)).resolve()
    select_idx = top100_indices(res)
    result = compute_material_factor_ih(
        args.task, root, res, select_idx,
        n_quad=args.quadrature_points, batch_size=args.batch_size,
        save=True, output_name="factor_IH_material_main.npz",
        factor_vjp_chunk=args.factor_vjp_chunk,
    )
    payload = write_observed_outputs(result, res)
    print(json.dumps(json_safe(payload), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
