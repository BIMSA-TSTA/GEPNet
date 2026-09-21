#!/usr/bin/env python3
"""Salmonella-aligned global-label HSSI null for FIP HGR.

This branch changes only the permutation null.  It reuses the all-SNP observed
Integrated Hessians, top-5% strength screen, material-cluster bootstrap, and
prelocked High-and-Stable scope from v15.  For each of 100 null replicates it:

1. globally permutes HGR across all 1,048 phenotype records;
2. keeps material/genotype/environment inputs fixed;
3. recomputes phenotype-dependent G and GxE prior weights;
4. refits the same full-data model for the locked 60 epochs; and
5. computes 25-point IH only for the prelocked sparse cross-product.

The resulting p-values test a random-label null, matching the permutation
logic in the Salmonella HSSI implementation.  They are model-attribution
screening p-values, not conditional GxE tests, FWER control, or causal effects.
The v15 within-environment null is retained unchanged as a stricter
environment-conditional sensitivity analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import fip_allsnp_hssi as v15
from hss_common import cluster_fingerprint


REVISION = "2026-08-31-fip-global-label-hssi-v16"
ANALYSIS_NAME = "all_snp_factor_hssi_global_label_v16"
TASK = v15.TASK
SEED = v15.SEED
EXPECTED_RECORDS = v15.EXPECTED_RECORDS
EXPECTED_MATERIALS = v15.EXPECTED_MATERIALS
EXPECTED_SNPS = v15.EXPECTED_SNPS
EXPECTED_FACTORS = v15.EXPECTED_FACTORS
PERMUTATION_R = v15.PERMUTATION_R
CELLWISE_ALPHA = v15.CELLWISE_ALPHA
FIXED_EPOCHS = 60
MODEL_BATCH_SIZE = 32
WEIGHT_CHUNK_SIZE = 8192


def output_dir(root: Path) -> Path:
    return v15.base_results(root) / ANALYSIS_NAME


def run_dir(root: Path, replicate: int) -> Path:
    return output_dir(root) / "global_null" / f"run_{int(replicate):03d}"


def permutation_npz(root: Path, replicate: int) -> Path:
    return output_dir(root) / "permutation" / f"permutation_{int(replicate):03d}.npz"


def permutation_json(root: Path, replicate: int) -> Path:
    return output_dir(root) / "permutation" / f"permutation_{int(replicate):03d}.json"


def numeric_fingerprint(values: np.ndarray) -> str:
    array = np.asarray(values, dtype=np.float32)
    digest = hashlib.sha256()
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def global_permute(values: np.ndarray, seed: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("global phenotype permutation requires a nontrivial 1D vector")
    return np.random.default_rng(int(seed)).permutation(values).astype(np.float32)


def empirical_cellwise_p(observed: np.ndarray, null: np.ndarray) -> np.ndarray:
    observed = np.asarray(observed, dtype=np.float64)
    null = np.asarray(null, dtype=np.float64)
    if null.ndim != 2 or observed.shape != (null.shape[1],):
        raise ValueError(f"observed/null shape mismatch: {observed.shape}, {null.shape}")
    return (1.0 + (null >= observed[None, :]).sum(axis=0)) / (null.shape[0] + 1.0)


def load_full_frame(root: Path) -> pd.DataFrame:
    data = root / "data/fip_hgr_full/split"
    train = pd.read_csv(data / "train.csv", low_memory=False)
    validation = pd.read_csv(data / "validation.csv", low_memory=False)
    full = pd.concat([train, validation], ignore_index=True).reset_index(drop=True)
    if len(full) != EXPECTED_RECORDS:
        raise ValueError(f"FIP full records={len(full)}, expected={EXPECTED_RECORDS}")
    if full["material_id"].astype(str).nunique() != EXPECTED_MATERIALS:
        raise ValueError("FIP material count changed")
    if full["sample_id"].astype(str).duplicated().any():
        raise ValueError("FIP full-data rows contain duplicate sample_id")
    return full


def global_permutation_frame(
    full: pd.DataFrame, seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = full.copy()
    source = pd.to_numeric(out["phenotype"], errors="raise").to_numpy(dtype=np.float32)
    permuted = global_permute(source, seed)
    out["phenotype"] = permuted
    env = out["environment_id"].astype(str)
    source_means = pd.Series(source).groupby(env, sort=True).mean()
    permuted_means = pd.Series(permuted).groupby(env, sort=True).mean()
    changed_env_means = int(
        (~np.isclose(source_means.to_numpy(), permuted_means.to_numpy(), rtol=0, atol=1e-9)).sum()
    )
    audit = {
        "randomization": "global phenotype permutation across all 1,048 records",
        "permutation_seed": int(seed),
        "n_records": int(len(source)),
        "n_environments": int(env.nunique()),
        "overall_phenotype_multiset_preserved": bool(
            np.array_equal(np.sort(source), np.sort(permuted))
        ),
        "phenotype_positions_changed_fraction": float(np.mean(source != permuted)),
        "environment_specific_distributions_preserved": False,
        "environment_means_changed": changed_env_means,
        "source_phenotype_fingerprint": numeric_fingerprint(source),
        "permuted_phenotype_fingerprint": numeric_fingerprint(permuted),
    }
    if not audit["overall_phenotype_multiset_preserved"]:
        raise RuntimeError("global permutation changed the overall phenotype multiset")
    if audit["phenotype_positions_changed_fraction"] <= 0.90:
        raise RuntimeError("global phenotype permutation changed too few record positions")
    return out, audit


def source_scope(root: Path) -> dict[str, Any]:
    scope = v15.load_scope(root)
    if int(scope["full_lattice_n_cells"]) != EXPECTED_SNPS * EXPECTED_FACTORS:
        raise ValueError("v15 all-SNP lattice changed")
    if int(scope["strength_n_cells"]) != 44_560:
        raise ValueError("v15 all-SNP top-5% scope changed")
    if int(scope["candidate_n_cells"]) <= 0:
        raise ValueError("v15 High-and-Stable scope is empty")
    return scope


def primary_training_contract(root: Path) -> dict[str, Any]:
    """Read the selected Methods-grid loss and raw dosage from the main refit."""
    model_assembly = v15.read_json(v15.base_results(root) / "assembly.json")
    model_args = model_assembly.get("args", {})
    pcc_weight = float(model_args["pcc_loss_weight"])
    mse_weight = float(model_args["rmse_weight"])
    loss_lambda = pcc_weight / 2.0
    if not np.isclose(mse_weight, 2.0 * (1.0 - loss_lambda), rtol=0.0, atol=1e-12):
        raise ValueError("main FIP checkpoint loss is not the Methods 2lambda/2(1-lambda) form")
    grid = v15.read_json(root / "config/grid_search.json")
    allowed = [float(value) for value in grid["parameters"]["loss_lambda"]]
    if loss_lambda not in allowed:
        raise ValueError(f"main FIP checkpoint lambda={loss_lambda} is outside {allowed}")
    prepare_audit = v15.read_json(root / "data/fip_hgr_full/prepare_audit.json")
    dosage_path = Path(prepare_audit["dosage"]["path"])
    if not dosage_path.is_file():
        raise FileNotFoundError(f"raw dosage recorded by preparation is missing: {dosage_path}")
    return {
        "loss_lambda": loss_lambda,
        "pcc_loss_weight": pcc_weight,
        "mse_loss_weight": mse_weight,
        "dosage_npz": dosage_path,
    }


def _model_is_compatible(root: Path, replicate: int) -> bool:
    run = run_dir(root, replicate)
    model = run / "model"
    required = (
        model / "model_full_data_final.pt",
        model / "assembly.json",
        model / "samples.csv",
        model / "run_audit.json",
        run / "global_randomization_audit.json",
    )
    if not all(path.is_file() for path in required):
        return False
    randomization = v15.read_json(run / "global_randomization_audit.json")
    trained = v15.read_json(model / "run_audit.json")
    contract = primary_training_contract(root)
    seed = SEED + int(replicate)
    return bool(
        randomization.get("revision") == REVISION
        and randomization.get("status") == "PASS"
        and int(randomization.get("replicate", -1)) == int(replicate)
        and int(randomization.get("phenotype_permutation_seed", -1)) == seed
        and randomization.get("randomization")
        == "global phenotype permutation across all 1,048 records"
        and bool(randomization.get("all_records_used_for_training"))
        and randomization.get("environment_holdout_joint_holdout_split_used") is False
        and trained.get("status") == "PASS"
        and int(trained.get("fixed_epoch", -1)) == FIXED_EPOCHS
        and int(trained.get("phenotype_permutation_seed", -1)) == seed
        and trained.get("phenotype_permutation_mode") == "global"
        and trained.get("randomization")
        == "global phenotype permutation across all 1,048 records"
        and float(trained.get("loss_lambda", -1.0)) == float(contract["loss_lambda"])
        and float(trained.get("pcc_loss_weight", -1.0)) == float(contract["pcc_loss_weight"])
        and float(trained.get("mse_loss_weight", -1.0)) == float(contract["mse_loss_weight"])
    )


def train_global_null(root: Path, replicate: int) -> tuple[Path, bool, float]:
    if _model_is_compatible(root, replicate):
        return run_dir(root, replicate) / "model", True, 0.0

    import prepare_fip_full as prepare
    import train_fip_hgr as train
    contract = primary_training_contract(root)

    started = time.time()
    run = run_dir(root, replicate)
    run.mkdir(parents=True, exist_ok=True)
    model = run / "model"
    randomization_seed = SEED + int(replicate)
    full = load_full_frame(root)
    permuted, permutation_audit = global_permutation_frame(full, randomization_seed)
    permuted.to_csv(run / "train_master_global_permuted.csv", index=False)

    raw = np.load(contract["dosage_npz"], allow_pickle=False)
    dosage = np.asarray(raw["allele2_dosage"], dtype=np.float32)
    material_ids = [str(value) for value in raw["material_ids"].tolist()]
    lookup = {value: i for i, value in enumerate(material_ids)}
    material_rows = np.asarray(
        [lookup[value] for value in permuted["material_id"].astype(str)],
        dtype=np.int64,
    )
    weights = run / "weights"
    prepare.compute_fip_weights(
        dosage=dosage,
        material_rows=material_rows,
        y=permuted["phenotype"].to_numpy(dtype=np.float32).astype(np.float64),
        env_labels=permuted["environment_id"].astype(str).to_numpy(),
        weights_dir=weights,
        seed=SEED,
        chunk_size=WEIGHT_CHUNK_SIZE,
        force_recompute=True,
    )
    train.run_fip_training(
        root=root,
        data_dir=root / "data/fip_hgr_full",
        output_dir=model,
        epochs=FIXED_EPOCHS,
        patience=0,
        batch_size=MODEL_BATCH_SIZE,
        num_workers=8,
        seed=SEED,
        phenotype_permutation_seed=randomization_seed,
        phenotype_permutation_mode="global",
        g_weight_override=weights / "g_weight.npy",
        gxe_weight_override=weights / "gxe_weight.npy",
        pcc_loss_weight=contract["pcc_loss_weight"],
        rmse_weight=contract["mse_loss_weight"],
    )
    training_preprocessing = v15.read_json(model / "preprocessing_summary.json")
    if training_preprocessing.get("phenotype_permutation_mode") != "global":
        raise RuntimeError("trained null model did not use global phenotype permutation")
    training_values = pd.read_csv(
        run / "train_master_global_permuted.csv", low_memory=False,
    )["phenotype"].to_numpy(dtype=np.float32)
    if numeric_fingerprint(training_values) != permutation_audit["permuted_phenotype_fingerprint"]:
        raise RuntimeError("saved global permutation fingerprint changed")
    training_hash = hashlib.sha256(training_values.astype(np.float32).tobytes()).hexdigest()
    if training_preprocessing.get("training_phenotype_fingerprint_float32") != training_hash:
        raise RuntimeError("training and weight-stage global permutations differ")
    payload = {
        "revision": REVISION,
        "status": "PASS",
        "task": TASK,
        "replicate": int(replicate),
        "model_seed": SEED,
        "phenotype_permutation_seed": randomization_seed,
        "prior_algorithm_seed": SEED,
        "randomization": "global phenotype permutation across all 1,048 records",
        "all_records_used_for_training": True,
        "environment_holdout_joint_holdout_split_used": False,
        "training_design": "fixed-epoch full-data explanatory refit",
        "loss_lambda": float(contract["loss_lambda"]),
        "pcc_loss_weight": float(contract["pcc_loss_weight"]),
        "mse_loss_weight": float(contract["mse_loss_weight"]),
        "weights_recomputed_from_global_permuted_y": True,
        "training_and_weight_permutation_fingerprint_identical": True,
        "elapsed_seconds": float(time.time() - started),
        **permutation_audit,
    }
    v15.write_json(run / "global_randomization_audit.json", payload)
    if not _model_is_compatible(root, replicate):
        raise RuntimeError("new global-label null model failed compatibility audit")
    return model, False, float(time.time() - started)


def mode_preflight(root: Path) -> dict[str, Any]:
    scope = source_scope(root)
    contract = primary_training_contract(root)
    benchmark = v15.read_json(v15.benchmark_path(root))
    required = (
        v15.material_path(root),
        v15.summary_path(root),
        v15.scope_path(root),
        v15.benchmark_path(root),
    )
    missing = [str(path) for path in required if not path.is_file()]
    payload = {
        "revision": REVISION,
        "status": "PASS" if not missing else "FAIL",
        "task": TASK,
        "null": "global random-label permutation across all 1,048 records",
        "salmonella_alignment": "global label permutation and per-cell empirical p",
        "environment_holdout_joint_holdout_split_used": False,
        "source_observed_revision": scope["revision"],
        "source_scope_fingerprint": scope["scope_fingerprint"],
        "full_lattice_n_cells": int(scope["full_lattice_n_cells"]),
        "strength_n_cells": int(scope["strength_n_cells"]),
        "candidate_n_cells": int(scope["candidate_n_cells"]),
        "unique_snp_count": int(scope["unique_snp_count"]),
        "unique_environment_factor_count": int(scope["unique_environment_factor_count"]),
        "computed_sparse_crossproduct_cells": int(scope["computed_sparse_crossproduct_cells"]),
        "selected_ih_batch_size": int(benchmark["selected_batch_size"]),
        "loss_lambda": float(contract["loss_lambda"]),
        "pcc_loss_weight": float(contract["pcc_loss_weight"]),
        "mse_loss_weight": float(contract["mse_loss_weight"]),
        "missing_source_files": missing,
    }
    output_dir(root).mkdir(parents=True, exist_ok=True)
    v15.write_json(output_dir(root) / "preflight.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if missing:
        raise RuntimeError(f"missing v15 observed/scope inputs: {missing}")
    return payload


def mode_permutation(root: Path, replicate: int) -> dict[str, Any]:
    if not 0 <= int(replicate) < PERMUTATION_R:
        raise ValueError("replicate must be 0-99")
    scope = source_scope(root)
    contract = primary_training_contract(root)
    output = permutation_npz(root, replicate)
    audit_path = permutation_json(root, replicate)
    if output.is_file() and audit_path.is_file():
        audit = v15.read_json(audit_path)
        if (
            audit.get("status") == "PASS"
            and audit.get("scope_fingerprint") == scope["scope_fingerprint"]
            and int(audit.get("replicate", -1)) == int(replicate)
            and audit.get("randomization")
            == "global phenotype permutation across all 1,048 records"
            and float(audit.get("loss_lambda", -1.0)) == float(contract["loss_lambda"])
        ):
            print(json.dumps(audit, indent=2, ensure_ascii=False))
            return audit

    total_started = time.time()
    model, model_reused, training_elapsed = train_global_null(root, replicate)
    unique_snps = np.asarray(scope["unique_snp_indices"], dtype=np.int64)
    unique_model_factors = np.asarray(scope["unique_model_factor_indices"], dtype=np.int64)
    result, actual_batch, ih_elapsed, peak = v15._run_ih(
        root,
        model,
        unique_snps,
        unique_model_factors,
        n_quad=v15.DEFAULT_QUADRATURE,
        requested_batch=v15._selected_batch(root),
        factor_vjp_chunk=v15.DEFAULT_FACTOR_VJP_CHUNK,
        save=False,
        output_name="unused_global_label_null.npz",
    )
    if cluster_fingerprint(result["material_ids"]) != scope["material_fingerprint"]:
        raise RuntimeError("global-label null material fingerprint differs from observed scope")
    mean_abs = np.asarray(result["mean_abs"], dtype=np.float64)
    mean_signed = np.asarray(result["mean_signed"], dtype=np.float64)
    expected_shape = (len(unique_snps), len(unique_model_factors))
    if mean_abs.shape != expected_shape or mean_signed.shape != expected_shape:
        raise ValueError(f"global-label sparse IH shape changed: {mean_abs.shape}")
    snp_local = np.asarray(scope["candidate_snp_local_indices"], dtype=np.int64)
    factor_local = np.asarray(scope["candidate_factor_local_indices"], dtype=np.int64)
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
        loss_lambda=float(contract["loss_lambda"]),
        material_fingerprint=np.asarray(scope["material_fingerprint"], dtype="U"),
        scope_fingerprint=np.asarray(scope["scope_fingerprint"], dtype="U"),
    )
    payload = {
        "revision": REVISION,
        "status": "PASS",
        "task": TASK,
        "replicate": int(replicate),
        "phenotype_permutation_seed": SEED + int(replicate),
        "model_seed": SEED,
        "loss_lambda": float(contract["loss_lambda"]),
        "pcc_loss_weight": float(contract["pcc_loss_weight"]),
        "mse_loss_weight": float(contract["mse_loss_weight"]),
        "randomization": "global phenotype permutation across all 1,048 records",
        "environment_specific_y_distribution_preserved": False,
        "material_genotype_environment_inputs_fixed": True,
        "environment_holdout_joint_holdout_split_used": False,
        "null_model_reused_in_this_invocation": bool(model_reused),
        "null_model_trained_for_global_label_analysis": True,
        "weights_recomputed_from_global_permuted_y": True,
        "candidate_n_cells": int(scope["candidate_n_cells"]),
        "unique_snp_count": int(scope["unique_snp_count"]),
        "unique_environment_factor_count": int(scope["unique_environment_factor_count"]),
        "sparse_crossproduct_n_cells": int(mean_abs.size),
        "requested_batch_size": int(v15._selected_batch(root)),
        "actual_batch_size": int(actual_batch),
        "quadrature_points": v15.DEFAULT_QUADRATURE,
        "factor_vjp_chunk": v15.DEFAULT_FACTOR_VJP_CHUNK,
        "training_elapsed_seconds": float(training_elapsed),
        "ih_elapsed_seconds": float(ih_elapsed),
        "total_elapsed_seconds": float(time.time() - total_started),
        "peak_cuda_memory_gib_during_ih": float(peak),
        "scope_fingerprint": scope["scope_fingerprint"],
        "output": str(output.resolve()),
    }
    v15.write_json(audit_path, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def mode_finalize(root: Path) -> dict[str, Any]:
    scope = source_scope(root)
    with np.load(v15.summary_path(root), allow_pickle=False) as data:
        mean_abs = np.asarray(data["mean_abs_ih"], dtype=np.float32)
        mean_signed = np.asarray(data["mean_signed_ih"], dtype=np.float32)
        strength = np.asarray(data["strength_top5pct"], dtype=bool)
        stability = np.asarray(data["bootstrap_frequency"], dtype=np.float32)
        stable = np.asarray(data["stability_pass"], dtype=bool)
    candidate_flat = np.asarray(scope["candidate_flat_indices"], dtype=np.int64)
    null_rows: list[np.ndarray] = []
    replicate_rows: list[dict[str, Any]] = []
    missing: list[int] = []
    for replicate in range(PERMUTATION_R):
        path = permutation_npz(root, replicate)
        audit_path = permutation_json(root, replicate)
        if not path.is_file() or not audit_path.is_file():
            missing.append(replicate)
            continue
        audit = v15.read_json(audit_path)
        if (
            audit.get("status") != "PASS"
            or audit.get("scope_fingerprint") != scope["scope_fingerprint"]
            or audit.get("randomization")
            != "global phenotype permutation across all 1,048 records"
        ):
            raise ValueError(f"global permutation audit mismatch: {audit_path}")
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(
                data["candidate_flat_indices"].astype(np.int64), candidate_flat,
            ):
                raise ValueError(f"candidate order mismatch: {path}")
            null_rows.append(np.asarray(data["candidate_mean_abs_ih"], dtype=np.float64))
        replicate_rows.append({
            "replicate": replicate,
            "phenotype_permutation_seed": audit["phenotype_permutation_seed"],
            "training_elapsed_seconds": audit["training_elapsed_seconds"],
            "ih_elapsed_seconds": audit["ih_elapsed_seconds"],
            "total_elapsed_seconds": audit["total_elapsed_seconds"],
        })
    if missing:
        raise RuntimeError(f"missing global-label permutation replicates={missing}")
    null = np.stack(null_rows, axis=0)
    observed = mean_abs.ravel()[candidate_flat]
    p_candidate = empirical_cellwise_p(observed, null)
    significant = p_candidate < CELLWISE_ALPHA
    snp_position = candidate_flat // EXPECTED_FACTORS
    factor_position = candidate_flat % EXPECTED_FACTORS
    factor_names = np.asarray(scope["primary_environment_factor_names"], dtype=str)
    metadata = v15._snp_metadata(root)
    rows = pd.DataFrame({
        "flat_index": candidate_flat,
        "snp_index": snp_position,
        "environment_factor_position": factor_position,
        "environment_factor_index": np.asarray(
            scope["primary_model_factor_indices"], dtype=np.int64,
        )[factor_position],
        "environment_factor": factor_names[factor_position],
        "material_mean_abs_ih": observed,
        "material_mean_signed_ih": mean_signed.ravel()[candidate_flat],
        "strength_top5pct": strength.ravel()[candidate_flat],
        "bootstrap_frequency": stability.ravel()[candidate_flat],
        "stability_pass": stable.ravel()[candidate_flat],
        "global_label_permutation_p": p_candidate,
        "global_label_permutation_pass": significant,
        "pass_all": significant,
    }).merge(metadata, on="snp_index", how="left", validate="many_to_one")
    out = output_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "High_Stable_tested_cells.csv", index=False)
    candidates = rows.loc[rows["pass_all"]].copy()
    candidates.to_csv(out / "HSSI_candidates.csv", index=False)
    pd.DataFrame(replicate_rows).to_csv(out / "permutation_replicates.csv", index=False)
    source_heatmap = v15.output_dir(root) / "top50_all_snp_IH_heatmap_signed.csv"
    if not source_heatmap.is_file():
        raise FileNotFoundError(source_heatmap)
    shutil.copy2(source_heatmap, out / source_heatmap.name)

    conditional_summary: dict[str, Any] = {"available": False}
    conditional_path = v15.output_dir(root) / "High_Stable_tested_cells.csv"
    if conditional_path.is_file():
        conditional = pd.read_csv(conditional_path, low_memory=False)
        conditional_p = pd.to_numeric(
            conditional["cellwise_permutation_p"], errors="raise",
        ).to_numpy(float)
        conditional_summary = {
            "available": True,
            "analysis": "v15 within-environment conditional sensitivity",
            "minimum_p": float(conditional_p.min()),
            "p_lt_0_05": int((conditional_p < 0.05).sum()),
            "n_candidates": int(pd.read_csv(v15.output_dir(root) / "HSSI_candidates.csv").shape[0]),
        }
    payload = {
        "revision": REVISION,
        "status": "PASS",
        "task": TASK,
        "analysis_role": (
            "Salmonella-aligned random-label HSSI model-attribution screen; "
            "not a conditional GxE test"
        ),
        "prediction_scenario": "fixed-epoch full-data explanatory refit; environment_holdout/joint_holdout not used",
        "environment_holdout_joint_holdout_split_used": False,
        "full_lattice_n_cells": EXPECTED_SNPS * EXPECTED_FACTORS,
        "strength_n_cells": int(strength.sum()),
        "permutation_tested_n_cells": int(len(candidate_flat)),
        "permutation_not_tested_n_cells": int(
            EXPECTED_SNPS * EXPECTED_FACTORS - len(candidate_flat)
        ),
        "n_candidates": int(len(candidates)),
        "high_strength": "top 5 percent of all 16,815 SNP x 53 factor cells",
        "stable": "material-cluster bootstrap top-5% frequency >=0.95",
        "significant": "cellwise global-label permutation p<0.05",
        "permutation_randomization": "HGR globally permuted across all 1,048 records",
        "environment_y_relationship_preserved_in_null": False,
        "bootstrap_replicates": v15.BOOTSTRAP_R,
        "permutation_replicates": PERMUTATION_R,
        "global_null_models_trained": PERMUTATION_R,
        "fixed_epoch": FIXED_EPOCHS,
        "maxT_used": False,
        "FWER_claim": False,
        "conditional_GxE_claim": False,
        "minimum_possible_p": 1.0 / (PERMUTATION_R + 1.0),
        "p_lt_0.05_max_null_exceedances": 4,
        "minimum_observed_p": float(p_candidate.min()),
        "scope_fingerprint": scope["scope_fingerprint"],
        "source_observed_revision": scope["revision"],
        "outside_scope_p_value": "not evaluated (NA)",
        "within_environment_sensitivity": conditional_summary,
    }
    v15.write_json(out / "HSSI_audit.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("preflight", "permutation", "finalize"), required=True,
    )
    parser.add_argument("--replicate", type=int, default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "preflight":
        mode_preflight(root)
    elif args.mode == "permutation":
        mode_permutation(root, args.replicate)
    else:
        mode_finalize(root)


if __name__ == "__main__":
    main()
