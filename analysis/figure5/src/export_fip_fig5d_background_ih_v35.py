#!/usr/bin/env python3
"""Recalculate only the four locked Fig. 5D pairs with a genotype background.

The four pairs remain those selected by the completed strict-HSS analysis.  No
HSS, bootstrap, label permutation, DML, or model training is performed here.
For each phenotype record, the signed factor-resolved Integrated Hessian is
computed from each of the same 128 representative real-genotype backgrounds
used by the first-order GradientSHAP workflow and then averaged over those
backgrounds.  The environmental reference remains the locked ``env_ref``.
"""

from __future__ import annotations

import argparse
import hashlib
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

from attribution_common import (  # noqa: E402
    _clear_attribution_missing_mask,
    _set_attribution_missing_mask,
    gauss_legendre,
    higher_order_sdpa_context,
    iter_sample_batches,
    load_model,
    load_samples_frame,
    representative_genotype_indices,
)


REVISION = "2026-09-11-fip-fig5d-background128-ih-v35"
EXPECTED_RECORDS = 1_048
EXPECTED_MATERIALS = 308
EXPECTED_ENVIRONMENTS = 7
EXPECTED_PAIRS = 4
DEFAULT_BACKGROUND_N = 128
DEFAULT_SEED = 3407


def snp_alias(snp_index: int) -> str:
    return f"SNP{int(snp_index) + 1:05d}"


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
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def load_locked_pairs(root: Path, selection_path: Path | None) -> pd.DataFrame:
    selection_path = selection_path or root / "config/FIP_FIG5_D_E_SELECTION_V35.csv"
    selection_path = selection_path if selection_path.is_absolute() else root / selection_path
    selection = pd.read_csv(selection_path, low_memory=False)
    required = {
        "analysis", "panel_order", "snp_index", "snp_alias",
        "environment_factor", "gene_id", "gene_symbol", "function",
        "evidence_ref", "evidence_summary",
    }
    missing = required - set(selection.columns)
    if missing:
        raise ValueError(f"selection table lacks columns: {sorted(missing)}")
    selected = selection.loc[selection["analysis"].eq("gxe_ih")].copy()
    selected = selected.sort_values("panel_order", kind="stable").reset_index(drop=True)
    if len(selected) != EXPECTED_PAIRS:
        raise ValueError(f"expected four locked GxE pairs, found {len(selected)}")
    if selected["panel_order"].astype(int).tolist() != [1, 2, 3, 4]:
        raise ValueError("GxE panel order must be 1,2,3,4")
    for row in selected.itertuples(index=False):
        if str(row.snp_alias) != snp_alias(int(row.snp_index)):
            raise ValueError(f"alias/index mismatch: {row.snp_alias} vs {row.snp_index}")

    candidate_path = (
        root / "results/fip_hgr/biocandidate_dml_v21/"
        "v20_candidates_gene_annotation.csv.gz"
    )
    candidates = pd.read_csv(candidate_path, low_memory=False)
    candidate_required = {
        "flat_index", "snp_index", "environment_factor_index",
        "environment_factor", "material_mean_abs_ih", "material_mean_signed_ih",
        "bootstrap_frequency", "global_label_permutation_p", "pass_all",
    }
    missing = candidate_required - set(candidates.columns)
    if missing:
        raise ValueError(f"strict-HSS candidate table lacks columns: {sorted(missing)}")
    candidates = candidates.loc[truthy(candidates["pass_all"])].copy()
    merged_rows: list[dict[str, Any]] = []
    for config in selected.itertuples(index=False):
        hit = candidates.loc[
            candidates["snp_index"].astype(int).eq(int(config.snp_index))
            & candidates["environment_factor"].astype(str).eq(str(config.environment_factor))
        ]
        if len(hit) != 1:
            raise ValueError(
                f"expected one original strict-HSS row for {config.snp_alias} × "
                f"{config.environment_factor}; found {len(hit)}"
            )
        old = hit.iloc[0]
        merged_rows.append({
            **config._asdict(),
            "environment_factor_index": int(old["environment_factor_index"]),
            "flat_index": int(old["flat_index"]),
            "selection_material_mean_abs_ih": float(old["material_mean_abs_ih"]),
            "selection_material_mean_signed_ih": float(old["material_mean_signed_ih"]),
            "selection_bootstrap_frequency": float(old["bootstrap_frequency"]),
            "selection_global_label_permutation_p": float(old["global_label_permutation_p"]),
        })
    return pd.DataFrame(merged_rows)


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
    factor_vjp_chunk: int = 3,
) -> torch.Tensor:
    """Return batch × selected-SNP × selected-factor IH for explicit baselines."""
    model.eval()
    if x_std.shape != baseline_std.shape:
        raise ValueError("foreground and background genotype tensors must have equal shape")
    if missing_mask is not None and missing_mask.shape != x_std.shape:
        raise ValueError("missing mask shape does not match foreground genotype tensor")
    base = baseline_std.detach()
    if missing_mask is not None:
        # Mean-imputed foreground cells are not attributed, matching the locked
        # missing-data policy used by the original IH workflow.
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
                for start in range(0, len(factors), int(factor_vjp_chunk)):
                    chosen = factors[start:start + int(factor_vjp_chunk)]
                    basis = torch.zeros(
                        len(chosen), len(x_std), env_x.shape[1],
                        device=x_std.device, dtype=grad_env.dtype,
                    )
                    for local, factor in enumerate(chosen.tolist()):
                        basis[local, :, factor] = delta_env[:, factor]
                    try:
                        mixed = torch.autograd.grad(
                            grad_env, selected_path, grad_outputs=basis,
                            retain_graph=True, is_grads_batched=True,
                        )[0].permute(1, 2, 0)
                    except (RuntimeError, TypeError) as exc:
                        if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
                            raise
                        pieces = []
                        for factor in chosen.tolist():
                            component = grad_env[:, factor] * delta_env[:, factor]
                            pieces.append(torch.autograd.grad(
                                component, selected_path, grad_outputs=ones,
                                retain_graph=True,
                            )[0])
                        mixed = torch.stack(pieces, dim=-1)
                    acc[:, :, start:start + len(chosen)] += ih_weight * mixed
        return delta_x[:, selected].unsqueeze(-1) * acc
    finally:
        _clear_attribution_missing_mask(model)


def recover_dosage(
    x_std: torch.Tensor,
    missing_mask: torch.Tensor | None,
    snp_indices: np.ndarray,
    snp_mean: np.ndarray,
    snp_std: np.ndarray,
) -> np.ndarray:
    selected = torch.as_tensor(snp_indices, dtype=torch.long, device=x_std.device)
    standardized = torch.index_select(x_std, 1, selected).detach().cpu().numpy().astype(float)
    raw = standardized * snp_std[snp_indices][None, :] + snp_mean[snp_indices][None, :]
    rounded = np.rint(raw)
    if missing_mask is None:
        missing = np.zeros_like(rounded, dtype=bool)
    else:
        missing = torch.index_select(
            missing_mask, 1, selected,
        ).detach().cpu().numpy().astype(bool)
    error = np.abs(raw[~missing] - rounded[~missing])
    if len(error) and float(error.max()) > 1.0e-3:
        raise RuntimeError(f"standardized genotype failed 0/1/2 recovery: {error.max()}")
    dosage = np.clip(rounded, 0, 2).astype(np.int8)
    dosage[missing] = -1
    return dosage


def load_backgrounds(
    root: Path,
    ctx: dict[str, Any],
    frame: pd.DataFrame,
    background_n: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    representatives, _ = representative_genotype_indices(frame)
    if int(background_n) > len(representatives):
        raise ValueError(
            f"requested {background_n} backgrounds but only {len(representatives)} materials exist"
        )
    rng = np.random.default_rng(int(seed))
    indices = np.sort(rng.choice(representatives, size=int(background_n), replace=False))
    pieces: list[np.ndarray] = []
    observed: list[np.ndarray] = []
    for batch in iter_sample_batches(
        "fip_hgr", root, indices, batch_size=min(32, len(indices)),
        res_dir=root / "results/fip_hgr", ctx=ctx,
    ):
        pieces.append(batch["x_std"].detach().cpu().numpy().astype(np.float32))
        observed.append(np.asarray(batch["sample_idx"], dtype=np.int64))
    seen = np.concatenate(observed)
    if not np.array_equal(seen, indices):
        raise RuntimeError("background sample ordering changed")
    backgrounds = np.concatenate(pieces)
    background_frame = frame.iloc[indices].copy().reset_index(drop=True)
    background_frame.insert(0, "background_order", np.arange(len(indices), dtype=int))
    background_frame.insert(1, "sample_index", indices)
    return backgrounds, indices, background_frame


def valid_chunk(
    path: Path,
    sample_indices: np.ndarray,
    selected_snps: np.ndarray,
    selected_factors: np.ndarray,
    background_hash: str,
    checkpoint_hash: str,
    n_quad: int,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            return (
                np.array_equal(saved["sample_indices"], sample_indices)
                and saved["signed_ih_pairs"].shape == (len(sample_indices), EXPECTED_PAIRS)
                and saved["genotype_012"].shape == (len(sample_indices), EXPECTED_PAIRS)
                and np.array_equal(saved["selected_snp_indices"], selected_snps)
                and np.array_equal(saved["selected_factor_indices"], selected_factors)
                and str(saved["background_sha256"].item()) == background_hash
                and str(saved["checkpoint_sha256"].item()) == checkpoint_hash
                and int(saved["quadrature_points"].item()) == int(n_quad)
                and str(saved["revision"].item()) == REVISION
            )
    except Exception:
        return False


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection-csv", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--background-n", type=int, default=DEFAULT_BACKGROUND_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--quadrature-points", type=int, default=25)
    parser.add_argument("--record-batch-size", type=int, default=2)
    parser.add_argument("--background-batch-size", type=int, default=8)
    parser.add_argument("--factor-vjp-chunk", type=int, default=3)
    parser.add_argument("--smoke-records", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 25 <= int(args.quadrature_points) <= 50:
        raise ValueError("production IH requires 25-50 quadrature points")
    if min(args.background_n, args.record_batch_size, args.background_batch_size) <= 0:
        raise ValueError("background and batch sizes must be positive")

    root = args.root.resolve()
    out = (
        args.output_dir
        or root / "results/fip_hgr/fig5d_background128_v35"
    ).resolve()
    out.mkdir(parents=True, exist_ok=True)
    chunks = out / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    pairs = load_locked_pairs(root, args.selection_csv)
    ctx = load_model("fip_hgr", root, root / "results/fip_hgr", smooth_dominance=True)
    frame = load_samples_frame(
        "fip_hgr", root, root / "results/fip_hgr",
    ).reset_index(drop=True)
    dimensions = (
        len(frame), frame["cluster_id"].nunique(), frame["env_index"].nunique(),
    )
    if dimensions != (EXPECTED_RECORDS, EXPECTED_MATERIALS, EXPECTED_ENVIRONMENTS):
        raise ValueError(f"locked FIP dimensions changed: {dimensions}")
    if not frame["partition"].astype(str).eq("full_train").all():
        raise ValueError("record-level IH requires the locked full_train refit")

    factor_names = [str(value) for value in ctx["env_feature_names"]]
    for row in pairs.itertuples(index=False):
        index = int(row.environment_factor_index)
        if factor_names[index] != str(row.environment_factor):
            raise ValueError(
                f"environment factor mismatch: {index} -> {factor_names[index]!r}, "
                f"selection has {row.environment_factor!r}"
            )
    selected_snps = pairs["snp_index"].astype(np.int64).to_numpy()
    unique_factors = np.sort(pairs["environment_factor_index"].astype(np.int64).unique())
    factor_lookup = {int(value): i for i, value in enumerate(unique_factors.tolist())}
    pair_factor_local = np.asarray([
        factor_lookup[int(value)] for value in pairs["environment_factor_index"]
    ], dtype=np.int64)
    pair_snp_local = np.arange(EXPECTED_PAIRS, dtype=np.int64)

    backgrounds, background_indices, background_frame = load_backgrounds(
        root, ctx, frame, int(args.background_n), int(args.seed),
    )
    background_hash = array_sha256(background_indices)
    background_frame.to_csv(out / "FIP_Fig5D_background_materials_v35.csv", index=False)
    checkpoint = Path(ctx["assembly"]["checkpoint"])
    checkpoint_hash = file_sha256(checkpoint)
    env_ref = np.asarray(ctx["assembly"]["env_ref"], dtype=np.float32)
    all_indices = np.arange(len(frame), dtype=np.int64)
    if args.smoke_records:
        all_indices = all_indices[: min(int(args.smoke_records), len(all_indices))]

    chunk_paths: list[Path] = []
    processed = 0
    for batch in iter_sample_batches(
        "fip_hgr", root, all_indices, batch_size=int(args.record_batch_size),
        res_dir=root / "results/fip_hgr", ctx=ctx,
    ):
        indices = np.asarray(batch["sample_idx"], dtype=np.int64)
        chunk_path = chunks / f"records_{int(indices[0]):04d}_{int(indices[-1]) + 1:04d}.npz"
        chunk_paths.append(chunk_path)
        if not args.force and valid_chunk(
            chunk_path, indices, selected_snps, unique_factors,
            background_hash, checkpoint_hash, int(args.quadrature_points),
        ):
            processed += len(indices)
            print(f"background IH reused: {processed}/{len(all_indices)}", flush=True)
            continue

        record_n = len(indices)
        summed = np.zeros((record_n, EXPECTED_PAIRS), dtype=np.float64)
        for bg_start in range(0, len(backgrounds), int(args.background_batch_size)):
            background = torch.as_tensor(
                backgrounds[bg_start:bg_start + int(args.background_batch_size)],
                device=ctx["device"],
            )
            background_batch_n = len(background)
            foreground = (
                batch["x_std"][:, None, :]
                .expand(record_n, background_batch_n, -1)
                .reshape(record_n * background_batch_n, -1)
            )
            baseline = (
                background[None, :, :]
                .expand(record_n, background_batch_n, -1)
                .reshape(record_n * background_batch_n, -1)
            )
            environments = (
                batch["env"][:, None, :]
                .expand(record_n, background_batch_n, -1)
                .reshape(record_n * background_batch_n, -1)
            )
            missing = None
            if batch["missing_mask"] is not None:
                missing = (
                    batch["missing_mask"][:, None, :]
                    .expand(record_n, background_batch_n, -1)
                    .reshape(record_n * background_batch_n, -1)
                )
            lattice = integrated_hessians_background(
                ctx["model"], foreground, environments, baseline,
                selected_snps, env_ref, factor_indices=unique_factors,
                n_quad=int(args.quadrature_points), missing_mask=missing,
                factor_vjp_chunk=int(args.factor_vjp_chunk),
            )
            lattice = (
                lattice.detach().cpu().numpy().astype(np.float64)
                .reshape(record_n, background_batch_n, len(selected_snps), len(unique_factors))
            )
            selected = lattice[:, :, pair_snp_local, pair_factor_local]
            summed += selected.sum(axis=1)
            del lattice, selected, foreground, baseline, environments, missing
        averaged = (summed / float(len(backgrounds))).astype(np.float32)
        dosage = recover_dosage(
            batch["x_std"], batch["missing_mask"], selected_snps,
            ctx["snp_mean"], ctx["snp_std"],
        )
        np.savez_compressed(
            chunk_path,
            sample_indices=indices,
            signed_ih_pairs=averaged,
            genotype_012=dosage,
            selected_snp_indices=selected_snps,
            selected_factor_indices=unique_factors,
            background_sample_indices=background_indices,
            background_sha256=np.asarray(background_hash, dtype="U"),
            checkpoint_sha256=np.asarray(checkpoint_hash, dtype="U"),
            quadrature_points=np.asarray(int(args.quadrature_points)),
            revision=np.asarray(REVISION, dtype="U"),
        )
        processed += len(indices)
        print(f"background IH computed: {processed}/{len(all_indices)}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    seen_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    dosage_parts: list[np.ndarray] = []
    for path in chunk_paths:
        with np.load(path, allow_pickle=False) as saved:
            seen_parts.append(np.asarray(saved["sample_indices"], dtype=np.int64))
            value_parts.append(np.asarray(saved["signed_ih_pairs"], dtype=np.float32))
            dosage_parts.append(np.asarray(saved["genotype_012"], dtype=np.int8))
    seen = np.concatenate(seen_parts)
    if not np.array_equal(seen, all_indices):
        raise RuntimeError("final chunk ordering changed")
    values = np.concatenate(value_parts)
    dosages = np.concatenate(dosage_parts)
    if not np.isfinite(values).all():
        raise RuntimeError("non-finite background-averaged IH detected")

    selected_frame = frame.iloc[all_indices].reset_index(drop=True)
    mean_abs, mean_signed = material_balanced_summary(selected_frame, values)
    env_map_path = (
        root / "results/fip_hgr/hss_annotation_dependence_v27/"
        "environment_value_map_v27.csv"
    )
    env_map = pd.read_csv(env_map_path, low_memory=False)
    env_map["environment_index"] = pd.to_numeric(
        env_map["environment_index"], errors="raise",
    ).astype(int)
    context = pd.DataFrame({
        "sample_index": all_indices,
        "material_id": selected_frame["cluster_id"].astype(str),
        "env_index": selected_frame["env_index"].astype(int),
        "env_label": selected_frame[
            "env_label" if "env_label" in selected_frame else "environment_id"
        ].astype(str),
    })
    parts: list[pd.DataFrame] = []
    for position, pair in pairs.iterrows():
        part = context.copy()
        part["panel_order"] = int(pair["panel_order"])
        part["snp_index"] = int(pair["snp_index"])
        part["snp_alias"] = str(pair["snp_alias"])
        part["gene_id"] = str(pair["gene_id"])
        part["gene_symbol"] = str(pair["gene_symbol"])
        part["function"] = str(pair["function"])
        part["environment_factor_index"] = int(pair["environment_factor_index"])
        part["environment_factor"] = str(pair["environment_factor"])
        part["genotype_012"] = dosages[:, position]
        part["signed_ih"] = values[:, position]
        part["background_material_mean_abs_ih"] = float(mean_abs[position])
        part["background_material_mean_signed_ih"] = float(mean_signed[position])
        part["background_n"] = int(args.background_n)
        part["background_seed"] = int(args.seed)
        part["selection_baseline"] = "raw dosage 0; original strict-HSS selection only"
        part["selection_material_mean_abs_ih"] = float(pair["selection_material_mean_abs_ih"])
        part["selection_material_mean_signed_ih"] = float(pair["selection_material_mean_signed_ih"])
        part["selection_bootstrap_frequency"] = float(pair["selection_bootstrap_frequency"])
        part["selection_global_label_permutation_p"] = float(
            pair["selection_global_label_permutation_p"]
        )
        part["evidence_ref"] = str(pair["evidence_ref"])
        part["evidence_summary"] = str(pair["evidence_summary"])
        mapping = env_map.loc[
            env_map["environment_factor"].astype(str).eq(str(pair["environment_factor"])),
            [
                "environment_index", "plot_value", "plot_scale",
                "raw_value", "model_scaled_value",
            ],
        ].copy()
        if len(mapping) != EXPECTED_ENVIRONMENTS:
            raise ValueError(f"environment map incomplete for {pair['environment_factor']}")
        part = part.merge(
            mapping, left_on="env_index", right_on="environment_index",
            how="left", validate="many_to_one",
        )
        if part["plot_value"].isna().any():
            raise ValueError(f"missing plot value for {pair['environment_factor']}")
        part = part.rename(columns={
            "plot_value": "environment_value",
            "plot_scale": "environment_scale",
        }).drop(columns=["environment_index"])
        part["ih_background_policy"] = (
            "mean IH over 128 representative real-genotype backgrounds; env_ref unchanged"
            if int(args.background_n) == 128
            else f"mean IH over {int(args.background_n)} representative real-genotype backgrounds; env_ref unchanged"
        )
        part["revision"] = REVISION
        part["checkpoint_sha256"] = checkpoint_hash
        part["background_sha256"] = background_hash
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    output_path = out / "FIP_Fig5D_GxE_record_values_background128_v35.csv.gz"
    result.to_csv(
        output_path, index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    status = "PASS" if len(all_indices) == EXPECTED_RECORDS and int(args.background_n) == 128 else "SMOKE"
    audit = {
        "revision": REVISION,
        "status": status,
        "task": "fip_hgr",
        "operation": "recalculate only four locked Fig5D pairs with a genotype-background IH",
        "training_performed": False,
        "DML_used": False,
        "HSS_rerun": False,
        "bootstrap_rerun": False,
        "permutation_rerun": False,
        "selection_policy": "four pairs locked from the completed raw-dosage-zero strict-HSS analysis",
        "IH_baseline_policy": "arithmetic mean of per-background IH over representative real genotypes",
        "background_matches_first_order_selection_rule": True,
        "background_n": int(args.background_n),
        "background_seed": int(args.seed),
        "background_sample_indices_sha256": background_hash,
        "environment_reference": "locked env_ref unchanged",
        "quadrature_points": int(args.quadrature_points),
        "n_records": int(len(all_indices)),
        "n_pairs": EXPECTED_PAIRS,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "output": str(output_path.resolve()),
        "background_materials_csv": str(
            (out / "FIP_Fig5D_background_materials_v35.csv").resolve()
        ),
        "interpretation": "predictive interaction attribution relative to the FIP genotype background; not causal",
    }
    write_json(out / "FIP_Fig5D_background_IH_v35_audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
