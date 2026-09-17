#!/usr/bin/env python3
"""Exploratory FIP all-SNP x environment-factor HSSI sensitivity analysis.

This branch deliberately does not overwrite the locked top-100 GradientSHAP
analysis.  It computes paper-formula, 25-point Integrated Hessians for all
16,815 FIP SNPs and the 53 primary numeric environment factors, selects the
observed top 5% cells, applies the same material-cluster bootstrap stability
criterion, and evaluates only the prelocked High-and-Stable cells against the
100 already-trained within-environment phenotype-permutation models.

The expensive null models are reused; this script never retrains them.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for value in (str(HERE), str(ROOT), str(ROOT / "vendor")):
    if value not in sys.path:
        sys.path.insert(0, value)

from environment_contract import feature_contract
from hss_common import cluster_fingerprint


REVISION = "2026-08-31-fip-all-snp-factor-hssi-sensitivity-v15"
TASK = "fip_hgr"
SEED = 3407
EXPECTED_SNPS = 16_815
EXPECTED_RECORDS = 1_048
EXPECTED_MATERIALS = 308
EXPECTED_FACTORS = 53
BOOTSTRAP_R = 100
PERMUTATION_R = 100
STRENGTH_FRACTION = 0.05
STABILITY_THRESHOLD = 0.95
CELLWISE_ALPHA = 0.05
DEFAULT_QUADRATURE = 25
DEFAULT_FACTOR_VJP_CHUNK = 8
ANALYSIS_NAME = "all_snp_factor_hssi_sensitivity_v15"


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def base_results(root: Path) -> Path:
    return root / "results" / TASK


def output_dir(root: Path) -> Path:
    return base_results(root) / ANALYSIS_NAME


def material_path(root: Path) -> Path:
    return output_dir(root) / "factor_IH_material_all_snps.npz"


def benchmark_path(root: Path) -> Path:
    return output_dir(root) / "all_snp_batch_benchmark.json"


def summary_path(root: Path) -> Path:
    return output_dir(root) / "observed_bootstrap_summary.npz"


def scope_path(root: Path) -> Path:
    return output_dir(root) / "high_stable_scope.json"


def permutation_npz(root: Path, replicate: int) -> Path:
    return output_dir(root) / "permutation" / f"permutation_{int(replicate):03d}.npz"


def permutation_json(root: Path, replicate: int) -> Path:
    return output_dir(root) / "permutation" / f"permutation_{int(replicate):03d}.json"


def primary_factor_indices() -> np.ndarray:
    values = np.asarray(feature_contract(TASK)["hss_feature_indices"], dtype=np.int64)
    if values.shape != (EXPECTED_FACTORS,) or len(np.unique(values)) != len(values):
        raise ValueError(f"FIP primary-factor contract changed: {values.shape}")
    return values


def assembly(root: Path) -> dict[str, Any]:
    payload = read_json(base_results(root) / "assembly.json")
    if int(payload.get("n_snps", -1)) != EXPECTED_SNPS:
        raise ValueError(f"expected {EXPECTED_SNPS} FIP SNPs, assembly={payload.get('n_snps')}")
    return payload


def all_snp_indices(root: Path) -> np.ndarray:
    return np.arange(int(assembly(root)["n_snps"]), dtype=np.int64)


def deterministic_record_indices(n_records: int, sample_size: int) -> np.ndarray:
    if not 1 <= int(sample_size) <= int(n_records):
        raise ValueError("benchmark record count outside available records")
    values = np.linspace(0, n_records - 1, int(sample_size), dtype=np.int64)
    values = np.unique(values)
    if len(values) != int(sample_size):
        raise RuntimeError("deterministic benchmark record selection produced duplicates")
    return values


def _selected_batch(root: Path) -> int:
    payload = read_json(benchmark_path(root))
    if payload.get("status") != "PASS":
        raise RuntimeError("all-SNP batch benchmark did not pass")
    return int(payload["selected_batch_size"])


def _run_ih(
    root: Path,
    res_dir: Path,
    select_idx: np.ndarray,
    factor_indices: np.ndarray,
    *,
    n_quad: int,
    requested_batch: int,
    factor_vjp_chunk: int,
    save: bool,
    output_name: str,
    record_indices: np.ndarray | None = None,
) -> tuple[dict[str, Any], int, float, float]:
    """Run exact IH with deterministic OOM fallback and return peak GPU GiB."""
    import torch
    from factor_ih import compute_material_factor_ih

    options: list[int] = []
    for value in (requested_batch, 8, 4, 2, 1):
        value = int(value)
        if 0 < value <= int(requested_batch) and value not in options:
            options.append(value)
    last_error: RuntimeError | None = None
    for batch_size in options:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        started = time.time()
        try:
            result = compute_material_factor_ih(
                TASK,
                root,
                res_dir,
                select_idx,
                n_quad=int(n_quad),
                batch_size=int(batch_size),
                save=bool(save),
                output_name=output_name,
                factor_indices=factor_indices,
                factor_vjp_chunk=min(int(factor_vjp_chunk), len(factor_indices)),
                empty_cache_interval=0,
                record_indices=record_indices,
            )
            elapsed = time.time() - started
            peak = (
                float(torch.cuda.max_memory_allocated()) / 1024**3
                if torch.cuda.is_available() else 0.0
            )
            return result, batch_size, elapsed, peak
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            # Keep only the message; retaining the traceback can retain the
            # failed higher-order autograd graph and defeat the OOM fallback.
            last_error = RuntimeError(str(exc))
            print(f"CUDA OOM at batch={batch_size}; retrying smaller batch", flush=True)
    raise RuntimeError(f"all all-SNP batch sizes failed: {last_error}")


def mode_benchmark(root: Path, records: int, batch_sizes: list[int]) -> dict[str, Any]:
    out = output_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    indices = deterministic_record_indices(EXPECTED_RECORDS, int(records))
    snps = all_snp_indices(root)
    factors = primary_factor_indices()
    rows: list[dict[str, Any]] = []
    reference_abs: np.ndarray | None = None
    reference_signed: np.ndarray | None = None
    for requested in batch_sizes:
        try:
            result, actual, elapsed, peak = _run_ih(
                root, base_results(root), snps, factors,
                n_quad=DEFAULT_QUADRATURE,
                requested_batch=int(requested),
                factor_vjp_chunk=DEFAULT_FACTOR_VJP_CHUNK,
                save=False,
                output_name="unused_all_snp_benchmark.npz",
                record_indices=indices,
            )
            mean_abs = np.asarray(result["mean_abs"], dtype=np.float64)
            mean_signed = np.asarray(result["mean_signed"], dtype=np.float64)
            if mean_abs.shape != (EXPECTED_SNPS, EXPECTED_FACTORS):
                raise ValueError(f"all-SNP benchmark shape={mean_abs.shape}")
            if reference_abs is None:
                reference_abs = mean_abs
                reference_signed = mean_signed
            abs_close = bool(np.allclose(mean_abs, reference_abs, rtol=5e-4, atol=1e-9))
            signed_close = bool(np.allclose(mean_signed, reference_signed, rtol=5e-4, atol=1e-9))
            rows.append({
                "requested_batch_size": int(requested),
                "actual_batch_size": int(actual),
                "status": "PASS" if abs_close and signed_close else "FAIL",
                "elapsed_seconds": float(elapsed),
                "records_per_second": float(len(indices) / elapsed),
                "peak_cuda_memory_gib": float(peak),
                "mean_abs_allclose": abs_close,
                "mean_signed_allclose": signed_close,
                "mean_abs_max_abs_error": float(np.max(np.abs(mean_abs - reference_abs))),
                "mean_signed_max_abs_error": float(np.max(np.abs(mean_signed - reference_signed))),
            })
            # compute_material_factor_ih returns its model context. Release it
            # before loading the next benchmark model.
            del result, mean_abs, mean_signed
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            rows.append({
                "requested_batch_size": int(requested), "actual_batch_size": None,
                "status": "OOM", "error": str(exc),
            })
    successful = [row for row in rows if row["status"] == "PASS"]
    if not successful:
        raise RuntimeError("no all-SNP benchmark batch size completed")
    selected = min(successful, key=lambda row: row["elapsed_seconds"])
    payload = {
        "revision": REVISION,
        "analysis_role": "exploratory sensitivity analysis; locked primary analysis unchanged",
        "task": TASK,
        "status": "PASS",
        "benchmark_records": int(len(indices)),
        "total_records": EXPECTED_RECORDS,
        "n_snps": EXPECTED_SNPS,
        "n_primary_environment_factors": EXPECTED_FACTORS,
        "full_lattice_n_cells": EXPECTED_SNPS * EXPECTED_FACTORS,
        "quadrature_points": DEFAULT_QUADRATURE,
        "factor_vjp_chunk": DEFAULT_FACTOR_VJP_CHUNK,
        "results": rows,
        "selected_batch_size": int(selected["actual_batch_size"]),
        "estimated_full_IH_hours_from_selected_rate": float(
            EXPECTED_RECORDS / selected["records_per_second"] / 3600.0
        ),
        "method_changes_other_than_batch_size": "none",
    }
    write_json(benchmark_path(root), payload)
    print(json.dumps(json_safe(payload), indent=2, ensure_ascii=False))
    return payload


def mode_observed(root: Path) -> dict[str, Any]:
    out = output_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    if material_path(root).is_file() and (out / "observed_audit.json").is_file():
        payload = read_json(out / "observed_audit.json")
        if payload.get("status") == "PASS":
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return payload
    requested_batch = _selected_batch(root)
    factors = primary_factor_indices()
    result, actual_batch, elapsed, peak = _run_ih(
        root, base_results(root), all_snp_indices(root), factors,
        n_quad=DEFAULT_QUADRATURE,
        requested_batch=requested_batch,
        factor_vjp_chunk=DEFAULT_FACTOR_VJP_CHUNK,
        save=True,
        output_name=f"{ANALYSIS_NAME}/{material_path(root).name}",
    )
    if result["material_abs"].shape != (EXPECTED_MATERIALS, EXPECTED_SNPS, EXPECTED_FACTORS):
        raise ValueError(f"unexpected all-SNP material tensor {result['material_abs'].shape}")
    payload = {
        "revision": REVISION,
        "task": TASK,
        "status": "PASS",
        "analysis_role": "exploratory sensitivity analysis; primary top-100 analysis unchanged",
        "n_records": int(result["n_records"]),
        "n_materials": int(result["n_materials"]),
        "n_snps": int(len(result["select_idx"])),
        "n_primary_environment_factors": len(result["feature_names"]),
        "full_lattice_shape": [EXPECTED_SNPS, EXPECTED_FACTORS],
        "full_lattice_n_cells": EXPECTED_SNPS * EXPECTED_FACTORS,
        "quadrature_points": DEFAULT_QUADRATURE,
        "requested_batch_size": requested_batch,
        "actual_batch_size": actual_batch,
        "factor_vjp_chunk": DEFAULT_FACTOR_VJP_CHUNK,
        "elapsed_seconds": elapsed,
        "peak_cuda_memory_gib": peak,
        "aggregation": "record IH -> within-material mean -> equal material mean",
        "material_tensor": str(material_path(root).resolve()),
    }
    if payload["n_records"] != EXPECTED_RECORDS or payload["n_materials"] != EXPECTED_MATERIALS:
        raise ValueError("all-SNP observed IH did not use the locked full FIP data")
    write_json(out / "observed_audit.json", payload)
    print(json.dumps(json_safe(payload), indent=2, ensure_ascii=False))
    return payload


def load_observed(root: Path) -> dict[str, Any]:
    path = material_path(root)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        required = {
            "material_abs_ih", "material_signed_ih", "material_ids",
            "material_record_counts", "select_idx", "environment_feature_names",
            "computed_model_factor_indices", "n_records", "quadrature_points",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"all-SNP material file lacks {sorted(missing)}")
        material_abs = np.asarray(data["material_abs_ih"], dtype=np.float32)
        material_signed = np.asarray(data["material_signed_ih"], dtype=np.float32)
        out = {name: np.asarray(data[name]) for name in required - {"material_abs_ih", "material_signed_ih"}}
    expected = (EXPECTED_MATERIALS, EXPECTED_SNPS, EXPECTED_FACTORS)
    if material_abs.shape != expected or material_signed.shape != expected:
        raise ValueError(f"all-SNP material shape={material_abs.shape}, expected={expected}")
    if not np.array_equal(out["select_idx"].astype(np.int64), np.arange(EXPECTED_SNPS)):
        raise ValueError("all-SNP material tensor SNP ordering changed")
    if not np.array_equal(out["computed_model_factor_indices"].astype(np.int64), primary_factor_indices()):
        raise ValueError("all-SNP material tensor factor ordering changed")
    return {
        "material_abs": material_abs,
        "material_signed": material_signed,
        "material_ids": out["material_ids"].astype(str),
        "record_counts": out["material_record_counts"].astype(np.int64),
        "snp_indices": out["select_idx"].astype(np.int64),
        "factor_names": out["environment_feature_names"].astype(str),
        "model_factor_indices": out["computed_model_factor_indices"].astype(np.int64),
        "n_records": int(out["n_records"]),
        "quadrature_points": int(out["quadrature_points"]),
    }


def _top_k(values: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(values)
    if not 0 < int(k) <= values.size:
        raise ValueError("invalid top-k request")
    if int(k) == values.size:
        return np.arange(values.size, dtype=np.int64)
    # Exact top-k membership without sorting all 891,195 cells.  If the cutoff
    # is tied, retain the lowest flat indices, matching a stable descending sort.
    partition = np.argpartition(values, values.size - int(k))[values.size - int(k):]
    cutoff = values[partition].min()
    greater = np.flatnonzero(values > cutoff)
    need = int(k) - len(greater)
    tied = np.flatnonzero(values == cutoff)[:need]
    selected = np.concatenate([greater, tied]).astype(np.int64)
    if len(selected) != int(k):
        raise RuntimeError("deterministic top-k selection failed")
    return selected


def _scope_fingerprint(
    candidate_flat: np.ndarray, material_ids: np.ndarray, factor_indices: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(REVISION.encode())
    digest.update(np.asarray(candidate_flat, dtype=np.int64).tobytes())
    digest.update(np.asarray(factor_indices, dtype=np.int64).tobytes())
    digest.update(cluster_fingerprint(material_ids).encode())
    return digest.hexdigest()


def mode_bootstrap_lock(root: Path) -> dict[str, Any]:
    out_dir = output_dir(root)
    observed = load_observed(root)
    material_abs = observed["material_abs"]
    material_signed = observed["material_signed"]
    n_cells = EXPECTED_SNPS * EXPECTED_FACTORS
    k = max(1, int(math.ceil(STRENGTH_FRACTION * n_cells)))
    mean_abs = material_abs.mean(axis=0, dtype=np.float64).astype(np.float32)
    mean_signed = material_signed.mean(axis=0, dtype=np.float64).astype(np.float32)
    high_flat = _top_k(mean_abs.ravel(), k)
    high = np.zeros(n_cells, dtype=bool)
    high[high_flat] = True
    frequency = np.zeros(n_cells, dtype=np.uint16)
    flat_material = material_abs.reshape(EXPECTED_MATERIALS, n_cells)
    started = time.time()
    for replicate in range(BOOTSTRAP_R):
        rng = np.random.default_rng(SEED + replicate)
        sampled = rng.integers(0, EXPECTED_MATERIALS, size=EXPECTED_MATERIALS)
        weights = np.bincount(sampled, minlength=EXPECTED_MATERIALS).astype(np.float32)
        weights /= float(EXPECTED_MATERIALS)
        bootstrap_mean = weights @ flat_material
        top = _top_k(bootstrap_mean, k)
        frequency[top] += 1
        print(f"all-SNP material bootstrap: {replicate + 1}/{BOOTSTRAP_R}", flush=True)
    bootstrap_frequency = frequency.astype(np.float32) / float(BOOTSTRAP_R)
    stable = bootstrap_frequency >= STABILITY_THRESHOLD
    candidate = high & stable
    candidate_flat = np.flatnonzero(candidate).astype(np.int64)
    snp_positions = candidate_flat // EXPECTED_FACTORS
    factor_positions = candidate_flat % EXPECTED_FACTORS
    unique_snps = np.unique(snp_positions).astype(np.int64)
    unique_factor_positions = np.unique(factor_positions).astype(np.int64)
    model_factors = observed["model_factor_indices"]
    unique_model_factors = model_factors[unique_factor_positions]
    snp_local_lookup = {int(v): i for i, v in enumerate(unique_snps.tolist())}
    factor_local_lookup = {int(v): i for i, v in enumerate(unique_factor_positions.tolist())}
    candidate_snp_local = np.asarray([snp_local_lookup[int(v)] for v in snp_positions], dtype=np.int64)
    candidate_factor_local = np.asarray([factor_local_lookup[int(v)] for v in factor_positions], dtype=np.int64)
    fingerprint = _scope_fingerprint(candidate_flat, observed["material_ids"], model_factors)
    np.savez_compressed(
        summary_path(root),
        mean_abs_ih=mean_abs,
        mean_signed_ih=mean_signed,
        strength_top5pct=high.reshape(EXPECTED_SNPS, EXPECTED_FACTORS),
        bootstrap_frequency=bootstrap_frequency.reshape(EXPECTED_SNPS, EXPECTED_FACTORS),
        stability_pass=stable.reshape(EXPECTED_SNPS, EXPECTED_FACTORS),
        candidate_high_stable=candidate.reshape(EXPECTED_SNPS, EXPECTED_FACTORS),
    )
    payload = {
        "revision": REVISION,
        "status": "LOCKED",
        "task": TASK,
        "analysis_role": "exploratory all-SNP IH sensitivity analysis",
        "full_lattice_shape": [EXPECTED_SNPS, EXPECTED_FACTORS],
        "full_lattice_n_cells": n_cells,
        "strength_fraction": STRENGTH_FRACTION,
        "strength_n_cells": int(k),
        "stability_threshold": STABILITY_THRESHOLD,
        "stable_n_cells_full_lattice": int(stable.sum()),
        "candidate_n_cells": int(len(candidate_flat)),
        "candidate_flat_indices": candidate_flat.tolist(),
        "candidate_snp_positions": snp_positions.tolist(),
        "candidate_primary_factor_positions": factor_positions.tolist(),
        "candidate_snp_local_indices": candidate_snp_local.tolist(),
        "candidate_factor_local_indices": candidate_factor_local.tolist(),
        "unique_snp_indices": unique_snps.tolist(),
        "unique_primary_factor_positions": unique_factor_positions.tolist(),
        "unique_model_factor_indices": unique_model_factors.tolist(),
        "unique_snp_count": int(len(unique_snps)),
        "unique_environment_factor_count": int(len(unique_factor_positions)),
        "computed_sparse_crossproduct_cells": int(len(unique_snps) * len(unique_factor_positions)),
        "primary_environment_factor_names": observed["factor_names"].tolist(),
        "primary_model_factor_indices": model_factors.tolist(),
        "material_fingerprint": cluster_fingerprint(observed["material_ids"]),
        "scope_fingerprint": fingerprint,
        "bootstrap_replicates": BOOTSTRAP_R,
        "bootstrap_elapsed_seconds": time.time() - started,
        "aggregation": "record IH -> within-material mean -> equal material mean",
        "scope_rule": (
            f"observed top {100 * STRENGTH_FRACTION:g}% IH AND material-cluster "
            f"bootstrap frequency >={STABILITY_THRESHOLD:g}"
        ),
        "permutation_results_read_before_lock": False,
    }
    write_json(scope_path(root), payload)
    print(json.dumps(json_safe({
        key: value for key, value in payload.items()
        if key not in {
            "candidate_flat_indices", "candidate_snp_positions",
            "candidate_primary_factor_positions", "candidate_snp_local_indices",
            "candidate_factor_local_indices", "unique_snp_indices",
            "unique_primary_factor_positions", "unique_model_factor_indices",
            "primary_environment_factor_names", "primary_model_factor_indices",
        }
    }), indent=2, ensure_ascii=False))
    return payload


def load_scope(root: Path) -> dict[str, Any]:
    payload = read_json(scope_path(root))
    if payload.get("revision") != REVISION or payload.get("status") != "LOCKED":
        raise ValueError("all-SNP High-and-Stable scope is not locked")
    # Read only the small identity members.  Do not inflate the two ~1.1 GiB
    # material tensors in every permutation array task.
    with np.load(material_path(root), allow_pickle=False) as data:
        material_ids = np.asarray(data["material_ids"]).astype(str)
    expected = _scope_fingerprint(
        np.asarray(payload["candidate_flat_indices"], dtype=np.int64),
        material_ids,
        np.asarray(payload["primary_model_factor_indices"], dtype=np.int64),
    )
    if payload.get("scope_fingerprint") != expected:
        raise ValueError("all-SNP scope fingerprint mismatch")
    return payload


def _reusable_null_model(root: Path, replicate: int) -> Path:
    from hssi_sparse_v14 import reusable_null_model

    model = reusable_null_model(TASK, base_results(root), int(replicate), 60)
    if model is None:
        raise FileNotFoundError(
            f"compatible FIP null model {replicate} is missing; this sensitivity branch refuses retraining"
        )
    return model


def mode_preflight_null_models(root: Path) -> dict[str, Any]:
    missing: list[int] = []
    for replicate in range(PERMUTATION_R):
        try:
            _reusable_null_model(root, replicate)
        except FileNotFoundError:
            missing.append(replicate)
    payload = {
        "revision": REVISION,
        "task": TASK,
        "status": "PASS" if not missing else "FAIL",
        "compatible_null_models": PERMUTATION_R - len(missing),
        "required_null_models": PERMUTATION_R,
        "missing_replicates": missing,
        "retraining_allowed": False,
    }
    write_json(output_dir(root) / "null_model_preflight.json", payload)
    print(json.dumps(payload, indent=2))
    if missing:
        raise RuntimeError(f"missing compatible null models: {missing}")
    return payload


def mode_permutation(root: Path, replicate: int) -> dict[str, Any]:
    if not 0 <= int(replicate) < PERMUTATION_R:
        raise ValueError("replicate must be 0-99")
    scope = load_scope(root)
    output = permutation_npz(root, replicate)
    audit_path = permutation_json(root, replicate)
    if output.is_file() and audit_path.is_file():
        audit = read_json(audit_path)
        if (
            audit.get("status") == "PASS"
            and audit.get("scope_fingerprint") == scope["scope_fingerprint"]
            and int(audit.get("replicate", -1)) == int(replicate)
        ):
            print(json.dumps(audit, indent=2))
            return audit
    model_dir = _reusable_null_model(root, replicate)
    unique_snps = np.asarray(scope["unique_snp_indices"], dtype=np.int64)
    unique_model_factors = np.asarray(scope["unique_model_factor_indices"], dtype=np.int64)
    if not len(unique_snps) or not len(unique_model_factors):
        raise RuntimeError("all-SNP High-and-Stable scope is empty")
    requested_batch = _selected_batch(root)
    result, actual_batch, elapsed, peak = _run_ih(
        root, model_dir, unique_snps, unique_model_factors,
        n_quad=DEFAULT_QUADRATURE,
        requested_batch=requested_batch,
        factor_vjp_chunk=DEFAULT_FACTOR_VJP_CHUNK,
        save=False,
        output_name="unused_all_snp_null.npz",
    )
    if cluster_fingerprint(result["material_ids"]) != scope["material_fingerprint"]:
        raise RuntimeError("null model material fingerprint differs from observed scope")
    snp_local = np.asarray(scope["candidate_snp_local_indices"], dtype=np.int64)
    factor_local = np.asarray(scope["candidate_factor_local_indices"], dtype=np.int64)
    mean_abs = np.asarray(result["mean_abs"], dtype=np.float64)
    mean_signed = np.asarray(result["mean_signed"], dtype=np.float64)
    expected_shape = (len(unique_snps), len(unique_model_factors))
    if mean_abs.shape != expected_shape or mean_signed.shape != expected_shape:
        raise ValueError(f"null sparse crossproduct={mean_abs.shape}, expected={expected_shape}")
    candidate_abs = mean_abs[snp_local, factor_local]
    candidate_signed = mean_signed[snp_local, factor_local]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        candidate_mean_abs_ih=candidate_abs.astype(np.float32),
        candidate_mean_signed_ih=candidate_signed.astype(np.float32),
        candidate_flat_indices=np.asarray(scope["candidate_flat_indices"], dtype=np.int64),
        replicate=int(replicate),
        phenotype_permutation_seed=SEED + int(replicate),
        model_seed=SEED,
        material_fingerprint=np.asarray(scope["material_fingerprint"], dtype="U"),
        scope_fingerprint=np.asarray(scope["scope_fingerprint"], dtype="U"),
    )
    payload = {
        "revision": REVISION,
        "task": TASK,
        "status": "PASS",
        "replicate": int(replicate),
        "phenotype_permutation_seed": SEED + int(replicate),
        "model_seed": SEED,
        "null_model_reused": True,
        "null_model_retrained": False,
        "candidate_n_cells": int(scope["candidate_n_cells"]),
        "unique_snp_count": int(scope["unique_snp_count"]),
        "unique_environment_factor_count": int(scope["unique_environment_factor_count"]),
        "requested_batch_size": requested_batch,
        "actual_batch_size": actual_batch,
        "quadrature_points": DEFAULT_QUADRATURE,
        "factor_vjp_chunk": DEFAULT_FACTOR_VJP_CHUNK,
        "elapsed_seconds": elapsed,
        "peak_cuda_memory_gib": peak,
        "scope_fingerprint": scope["scope_fingerprint"],
        "output": str(output.resolve()),
    }
    write_json(audit_path, payload)
    print(json.dumps(json_safe(payload), indent=2))
    return payload


def _snp_metadata(root: Path) -> pd.DataFrame:
    from attribution_common import snp_info_path

    path = snp_info_path(assembly(root))
    frame = pd.read_csv(path, low_memory=False).reset_index(drop=True)
    if len(frame) != EXPECTED_SNPS:
        raise ValueError(f"SNP metadata rows={len(frame)}, expected={EXPECTED_SNPS}")
    expected = np.arange(EXPECTED_SNPS, dtype=np.int64)
    if "snp_index" in frame:
        if not np.array_equal(frame["snp_index"].to_numpy(dtype=np.int64), expected):
            raise ValueError("SNP metadata index column is not canonical")
    else:
        frame.insert(0, "snp_index", expected)
    return frame


def mode_finalize(root: Path) -> dict[str, Any]:
    scope = load_scope(root)
    with np.load(summary_path(root), allow_pickle=False) as data:
        mean_abs = np.asarray(data["mean_abs_ih"], dtype=np.float32)
        mean_signed = np.asarray(data["mean_signed_ih"], dtype=np.float32)
        strength = np.asarray(data["strength_top5pct"], dtype=bool)
        stability = np.asarray(data["bootstrap_frequency"], dtype=np.float32)
        stable = np.asarray(data["stability_pass"], dtype=bool)
    candidate_flat = np.asarray(scope["candidate_flat_indices"], dtype=np.int64)
    null_rows: list[np.ndarray] = []
    missing: list[int] = []
    for replicate in range(PERMUTATION_R):
        path = permutation_npz(root, replicate)
        audit_path = permutation_json(root, replicate)
        if not path.is_file() or not audit_path.is_file():
            missing.append(replicate)
            continue
        audit = read_json(audit_path)
        if audit.get("scope_fingerprint") != scope["scope_fingerprint"]:
            raise ValueError(f"permutation scope mismatch: {audit_path}")
        with np.load(path, allow_pickle=False) as data:
            if data["candidate_flat_indices"].astype(np.int64).tolist() != candidate_flat.tolist():
                raise ValueError(f"candidate order mismatch: {path}")
            null_rows.append(np.asarray(data["candidate_mean_abs_ih"], dtype=np.float64))
    if missing:
        raise RuntimeError(f"missing all-SNP permutation replicates={missing}")
    null = np.stack(null_rows, axis=0)
    observed_candidate = mean_abs.ravel()[candidate_flat]
    p_candidate = (1.0 + (null >= observed_candidate[None, :]).sum(axis=0)) / 101.0
    significant_candidate = p_candidate < CELLWISE_ALPHA
    final_flat = candidate_flat[significant_candidate]
    snp_position = candidate_flat // EXPECTED_FACTORS
    factor_position = candidate_flat % EXPECTED_FACTORS
    factor_names = np.asarray(scope["primary_environment_factor_names"], dtype=str)
    metadata = _snp_metadata(root)
    rows = pd.DataFrame({
        "flat_index": candidate_flat,
        "snp_index": snp_position,
        "environment_factor_position": factor_position,
        "environment_factor_index": np.asarray(scope["primary_model_factor_indices"], dtype=np.int64)[factor_position],
        "environment_factor": factor_names[factor_position],
        "material_mean_abs_ih": mean_abs.ravel()[candidate_flat],
        "material_mean_signed_ih": mean_signed.ravel()[candidate_flat],
        "strength_top5pct": strength.ravel()[candidate_flat],
        "bootstrap_frequency": stability.ravel()[candidate_flat],
        "stability_pass": stable.ravel()[candidate_flat],
        "cellwise_permutation_p": p_candidate,
        "cellwise_permutation_pass": significant_candidate,
        "pass_all": significant_candidate,
    })
    rows = rows.merge(metadata, on="snp_index", how="left", validate="many_to_one")
    rows.to_csv(output_dir(root) / "High_Stable_tested_cells.csv", index=False)
    candidates = rows.loc[rows["pass_all"]].copy()
    candidates.to_csv(output_dir(root) / "HSSI_candidates.csv", index=False)

    # Save the observed High set too; p-values remain NA outside the prelocked
    # High-and-Stable scope and are never encoded as one.
    high_flat = np.flatnonzero(strength.ravel()).astype(np.int64)
    high_snp = high_flat // EXPECTED_FACTORS
    high_factor = high_flat % EXPECTED_FACTORS
    high_table = pd.DataFrame({
        "flat_index": high_flat,
        "snp_index": high_snp,
        "environment_factor_position": high_factor,
        "environment_factor": factor_names[high_factor],
        "material_mean_abs_ih": mean_abs.ravel()[high_flat],
        "material_mean_signed_ih": mean_signed.ravel()[high_flat],
        "bootstrap_frequency": stability.ravel()[high_flat],
        "stability_pass": stable.ravel()[high_flat],
    })
    high_table = high_table.merge(metadata, on="snp_index", how="left", validate="many_to_one")
    high_table.to_csv(output_dir(root) / "High_top5pct_cells.csv.gz", index=False, compression="gzip")

    snp_strength = mean_abs.mean(axis=1)
    top50 = np.argsort(-snp_strength, kind="stable")[:50]
    heat = pd.DataFrame(mean_signed[top50], columns=factor_names)
    heat.insert(0, "mean_abs_ih_across_primary_factors", snp_strength[top50])
    heat.insert(0, "snp_index", top50)
    heat.to_csv(output_dir(root) / "top50_all_snp_IH_heatmap_signed.csv", index=False)

    payload = {
        "revision": REVISION,
        "task": TASK,
        "status": "PASS",
        "analysis_role": "exploratory all-SNP IH sensitivity analysis; primary analysis unchanged",
        "full_lattice_n_cells": EXPECTED_SNPS * EXPECTED_FACTORS,
        "strength_n_cells": int(strength.sum()),
        "permutation_tested_n_cells": int(len(candidate_flat)),
        "permutation_not_tested_n_cells": int(EXPECTED_SNPS * EXPECTED_FACTORS - len(candidate_flat)),
        "n_candidates": int(len(final_flat)),
        "high_strength": "top 5 percent of all 16,815 SNP x 53 factor cells",
        "stable": "material-cluster bootstrap top-5% frequency >=0.95",
        "significant": "cellwise within-environment phenotype-permutation p<0.05",
        "bootstrap_replicates": BOOTSTRAP_R,
        "permutation_replicates": PERMUTATION_R,
        "null_models_reused": 100,
        "null_models_retrained": 0,
        "maxT_used": False,
        "FWER_claim": False,
        "minimum_possible_p": 1.0 / 101.0,
        "p_lt_0.05_max_null_exceedances": 4,
        "scope_fingerprint": scope["scope_fingerprint"],
        "outside_scope_p_value": "not evaluated (NA)",
    }
    write_json(output_dir(root) / "HSSI_audit.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def parse_batches(value: str) -> list[int]:
    batches = [int(item.strip()) for item in str(value).split(",") if item.strip()]
    if not batches or any(item <= 0 for item in batches):
        raise argparse.ArgumentTypeError("batch sizes must be comma-separated positive integers")
    return batches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("benchmark", "observed", "bootstrap-lock", "null-preflight", "permutation", "finalize"),
        required=True,
    )
    parser.add_argument("--records", type=int, default=64)
    parser.add_argument("--batch-sizes", type=parse_batches, default=parse_batches("16,32,48,64"))
    parser.add_argument("--replicate", type=int, default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "benchmark":
        mode_benchmark(root, args.records, args.batch_sizes)
    elif args.mode == "observed":
        mode_observed(root)
    elif args.mode == "bootstrap-lock":
        mode_bootstrap_lock(root)
    elif args.mode == "null-preflight":
        mode_preflight_null_models(root)
    elif args.mode == "permutation":
        mode_permutation(root, args.replicate)
    else:
        mode_finalize(root)


if __name__ == "__main__":
    main()
