#!/usr/bin/env python3
"""High-strength, Significant and Stable SNP x environment-factor IH.

Locked v13 thresholds/repetitions:
  High       material-balanced mean |IH| in the top 5% of the fixed lattice
  Significant cellwise empirical within-environment phenotype-permutation p<0.05
  Stable     material-cluster bootstrap top-5% frequency >=0.95
  bootstrap R=100; permutation R=100; no maxT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for value in (str(HERE), str(ROOT), str(ROOT / "vendor")):
    if value not in sys.path:
        sys.path.insert(0, value)

SEED = 3407


def fig5_root() -> Path:
    return Path(os.environ.get(
        "FIG5_ROOT", str(Path(__file__).resolve().parent.parent),
    )).resolve()


def results_dir(task: str, root: Path) -> Path:
    return root / "results" / task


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

BOOTSTRAP_R = 100
PERMUTATION_R = 100
STRENGTH_FRACTION = 0.05
STABILITY_THRESHOLD = 0.95
CELLWISE_ALPHA = 0.05


def material_path(res: Path) -> Path:
    return res / "factor_IH_material_main.npz"


def grid_path(res: Path) -> Path:
    return res / "factor_hssi_grid.json"


def load_observed(res: Path) -> dict[str, Any]:
    path = material_path(res)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        required = {
            "material_abs_ih", "material_signed_ih", "material_ids",
            "material_record_counts", "select_idx", "environment_feature_names",
            "hss_feature_indices", "n_records",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{path} lacks {sorted(missing)}")
        out = {name: np.asarray(data[name]) for name in required}
    abs_ih = out["material_abs_ih"].astype(np.float32)
    signed = out["material_signed_ih"].astype(np.float32)
    if abs_ih.shape != signed.shape or abs_ih.ndim != 3:
        raise ValueError("material factor IH must be material x SNP x factor")
    material_ids = out["material_ids"].astype(str)
    if len(material_ids) != len(set(material_ids.tolist())):
        raise ValueError("material tensor contains duplicate materials")
    hss_idx = out["hss_feature_indices"].astype(np.int64)
    return {
        "path": path,
        "abs": abs_ih,
        "signed": signed,
        "material_ids": material_ids,
        "record_counts": out["material_record_counts"].astype(np.int64),
        "select_idx": out["select_idx"].astype(np.int64),
        "feature_names": out["environment_feature_names"].astype(str),
        "hss_indices": hss_idx,
        "primary_abs": abs_ih[:, :, hss_idx],
        "primary_signed": signed[:, :, hss_idx],
        "n_records": int(out["n_records"]),
    }


def cluster_fingerprint(values: np.ndarray) -> str:
    return hashlib.sha256("\n".join(sorted(values.astype(str).tolist())).encode()).hexdigest()


def mode_grid(task: str, res: Path) -> dict[str, Any]:
    observed = load_observed(res)
    mean_abs = observed["primary_abs"].mean(axis=0)
    mean_signed = observed["primary_signed"].mean(axis=0)
    n_cells = int(mean_abs.size)
    k = max(1, int(np.ceil(STRENGTH_FRACTION * n_cells)))
    flat = mean_abs.ravel()
    strength_cells = np.argsort(-flat, kind="stable")[:k]
    payload = {
        "task": task,
        "unit": "SNP x numeric environment factor",
        "n_records": observed["n_records"],
        "n_materials": int(len(observed["material_ids"])),
        "n_snps": int(mean_abs.shape[0]),
        "n_environment_factors": int(mean_abs.shape[1]),
        "n_cells": n_cells,
        "k_top5pct": k,
        "strength_fraction": STRENGTH_FRACTION,
        "strength_cells": strength_cells.astype(int).tolist(),
        "mean_abs_ih": mean_abs.tolist(),
        "mean_signed_ih": mean_signed.tolist(),
        "snp_indices": observed["select_idx"].astype(int).tolist(),
        "environment_factor_indices": observed["hss_indices"].astype(int).tolist(),
        "environment_factor_names": observed["feature_names"][observed["hss_indices"]].tolist(),
        "material_fingerprint": cluster_fingerprint(observed["material_ids"]),
        "aggregation": "record IH -> within-material mean -> equal material mean",
    }
    write_json(grid_path(res), payload)
    print(json.dumps(json_safe(payload), indent=2, ensure_ascii=False))
    return payload


def load_grid(res: Path) -> dict[str, Any]:
    path = grid_path(res)
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def mode_bootstrap(task: str, res: Path, replicate: int) -> dict[str, Any]:
    if not 0 <= int(replicate) < BOOTSTRAP_R:
        raise ValueError("bootstrap replicate must be 0-99")
    observed = load_observed(res)
    grid = load_grid(res)
    rng = np.random.default_rng(SEED + int(replicate))
    sampled = rng.integers(0, len(observed["material_ids"]), size=len(observed["material_ids"]))
    flat = observed["primary_abs"][sampled].mean(axis=0).ravel()
    top = np.argsort(-flat, kind="stable")[:int(grid["k_top5pct"])]
    payload = {
        "task": task,
        "replicate": int(replicate),
        "seed": int(SEED + int(replicate)),
        "resampling_unit": "material/genotype cluster",
        "n_materials": int(len(observed["material_ids"])),
        "material_fingerprint": cluster_fingerprint(observed["material_ids"]),
        "top_cells": np.sort(top).astype(int).tolist(),
    }
    directory = res / "factor_bootstrap"
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / f"bootstrap_{int(replicate):03d}.json", payload)
    return payload


def _permute_within_environment(
    frame: pd.DataFrame, env_col: str, target_col: str, seed: int,
) -> pd.DataFrame:
    out = frame.copy()
    values = pd.to_numeric(out[target_col], errors="raise").to_numpy(dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    for _, indices in out.groupby(env_col, sort=True).groups.items():
        idx = np.asarray(list(indices), dtype=np.int64)
        values[idx] = rng.permutation(values[idx])
    out[target_col] = values
    return out


def _train_g2f_null(root: Path, res: Path, replicate: int, epochs: int) -> Path:
    import prepare_g2f_full as prepare
    import train_g2f_ft as train

    data = root / "data/g2f_ft_full"
    run = res / "factor_permutation" / f"run_{replicate:03d}"
    model_dir = run / "model"
    randomization_seed = SEED + int(replicate)
    master = pd.read_csv(data / "train_master.csv", low_memory=False)
    audit = json.loads((data / "prepare_audit.json").read_text(encoding="utf-8"))
    target = str(audit["target_col"])
    permuted = _permute_within_environment(master, "Env", target, randomization_seed)
    run.mkdir(parents=True, exist_ok=True)
    master_path = run / "train_master_permuted.csv"
    permuted.to_csv(master_path, index=False)
    weights = run / "weights"
    geno = audit["genotype_resources"]
    all_indices = np.arange(len(permuted), dtype=np.int64)
    prepare.compute_full_weights(
        memmap_path=Path(geno["full_memmap_path"]),
        n_full=int(geno["full_n_hybrids"]), n_snps=int(geno["full_n_snps"]),
        train_rows=permuted["snp_row_index"].to_numpy(dtype=np.int64),
        y=permuted[target].to_numpy(dtype=np.float64),
        env_labels=permuted["Env"].astype(str).to_numpy(),
        weights_dir=weights, seed=SEED, chunk_size=8192,
        force_recompute=True,
    )
    snp_info = pd.read_csv(data / "snp_resources/snp_info.csv", low_memory=False)
    snp_info[["snp_index", "chrom", "pos"]].to_csv(weights / "gwas_snp_index.csv", index=False)
    prepare.write_manifest_and_complete(
        weights, all_indices,
        {"trait": target, "dataset": "G2F", "seed": SEED,
         "phenotype_permutation_seed": randomization_seed,
         "randomization": "phenotype within environment"},
    )
    metrics = train.run_g2f_training(
        root=root, data_dir=data, output_dir=model_dir,
        epochs=int(epochs), patience=0, batch_size=128, num_workers=8,
        seed=SEED, pcc_loss_weight=1.5, rmse_weight=0.5,
        target_col_override=target, train_master_override=master_path,
        weights_dir_override=weights,
    )
    train.write_assembly(root, data, model_dir, metrics, SEED, weights_dir=weights)
    write_json(run / "randomization_audit.json", {
        "task": "g2f_ft", "replicate": int(replicate),
        "model_seed": SEED, "phenotype_permutation_seed": randomization_seed,
        "prior_algorithm_seed": SEED,
        "randomization": "phenotype permuted within each environment",
        "all_records_used_for_training": True,
    })
    return model_dir


def _train_fip_null(root: Path, res: Path, replicate: int, epochs: int) -> Path:
    import prepare_fip_full as prepare
    import train_fip_hgr as train

    data = root / "data/fip_hgr_full"
    run = res / "factor_permutation" / f"run_{replicate:03d}"
    model_dir = run / "model"
    randomization_seed = SEED + int(replicate)
    train_frame = pd.read_csv(data / "split/train.csv", low_memory=False)
    validation_frame = pd.read_csv(data / "split/validation.csv", low_memory=False)
    full = pd.concat([train_frame, validation_frame], ignore_index=True)
    permuted = _permute_within_environment(
        full, "environment_id", "phenotype", randomization_seed,
    )
    raw = np.load(prepare.DEFAULT_DOSAGE_NPZ, allow_pickle=False)
    dosage = np.asarray(raw["allele2_dosage"], dtype=np.float32)
    material_ids = [str(x) for x in raw["material_ids"].tolist()]
    lookup = {value: i for i, value in enumerate(material_ids)}
    material_rows = np.asarray(
        [lookup[value] for value in permuted["material_id"].astype(str)], dtype=np.int64,
    )
    weights = run / "weights"
    prepare.compute_fip_weights(
        dosage=dosage, material_rows=material_rows,
        y=permuted["phenotype"].to_numpy(dtype=np.float64),
        env_labels=permuted["environment_id"].astype(str).to_numpy(),
        weights_dir=weights, seed=SEED, chunk_size=8192,
        force_recompute=True,
    )
    train.run_fip_training(
        root=root, data_dir=data, output_dir=model_dir,
        epochs=int(epochs), patience=0, batch_size=32, num_workers=8,
        seed=SEED, phenotype_permutation_seed=randomization_seed,
        g_weight_override=weights / "g_weight.npy",
        gxe_weight_override=weights / "gxe_weight.npy",
        pcc_loss_weight=1.5, rmse_weight=0.5,
    )
    write_json(run / "randomization_audit.json", {
        "task": "fip_hgr", "replicate": int(replicate),
        "model_seed": SEED, "phenotype_permutation_seed": randomization_seed,
        "prior_algorithm_seed": SEED,
        "randomization": "phenotype permuted within each environment",
        "all_records_used_for_training": True,
    })
    return model_dir


def mode_permutation(
    task: str, root: Path, res: Path, replicate: int,
    epochs: int, n_quad: int, batch_size: int,
) -> dict[str, Any]:
    from factor_ih import compute_material_factor_ih

    if not 0 <= int(replicate) < PERMUTATION_R:
        raise ValueError("permutation replicate must be 0-99")
    observed = load_observed(res)
    directory = res / "factor_permutation"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"permutation_{replicate:03d}.npz"
    audit_path = directory / f"permutation_{replicate:03d}.json"
    if output.is_file() and audit_path.is_file():
        with np.load(output, allow_pickle=False) as data:
            valid = (
                tuple(data["mean_abs_ih"].shape) == tuple(observed["primary_abs"].shape[1:])
                and np.array_equal(data["select_idx"], observed["select_idx"])
                and data["environment_feature_names"].astype(str).tolist()
                == observed["feature_names"][observed["hss_indices"]].tolist()
                and int(data["replicate"]) == int(replicate)
                and int(data["phenotype_permutation_seed"]) == int(SEED + replicate)
            )
            if valid:
                return json.loads(audit_path.read_text(encoding="utf-8"))
    model_dir = (
        _train_g2f_null(root, res, replicate, epochs)
        if task == "g2f_ft" else
        _train_fip_null(root, res, replicate, epochs)
    )
    result = compute_material_factor_ih(
        task, root, model_dir, observed["select_idx"],
        n_quad=int(n_quad), batch_size=int(batch_size), save=False,
        output_name="unused.npz",
        factor_indices=observed["hss_indices"],
    )
    if cluster_fingerprint(result["material_ids"]) != cluster_fingerprint(observed["material_ids"]):
        raise RuntimeError("null attribution material set differs from observed material set")
    np.savez_compressed(
        output,
        mean_abs_ih=np.asarray(result["mean_abs"], dtype=np.float32),
        mean_signed_ih=np.asarray(result["mean_signed"], dtype=np.float32),
        select_idx=observed["select_idx"],
        environment_feature_names=np.asarray(result["feature_names"], dtype="U"),
        replicate=int(replicate),
        phenotype_permutation_seed=int(SEED + int(replicate)),
        material_fingerprint=cluster_fingerprint(result["material_ids"]),
    )
    payload = {
        "task": task, "replicate": int(replicate),
        "model_seed": SEED, "phenotype_permutation_seed": int(SEED + int(replicate)),
        "prior_algorithm_seed": SEED,
        "randomization": "phenotype within environment",
        "model_training_records": int(result["n_records"]),
        "attribution_records": int(result["n_records"]),
        "attribution_materials": int(result["n_materials"]),
        "lattice_shape_primary_environment_features": list(result["mean_abs"].shape),
        "quadrature_points": int(n_quad),
        "output": str(output.resolve()),
    }
    write_json(audit_path, payload)
    return payload


def mode_finalize(task: str, res: Path) -> dict[str, Any]:
    observed = load_observed(res)
    grid = load_grid(res)
    expected_fingerprint = cluster_fingerprint(observed["material_ids"])
    if grid.get("material_fingerprint") != expected_fingerprint:
        raise ValueError("HSSI grid material fingerprint differs from observed IH")
    bootstrap_paths = [res / "factor_bootstrap" / f"bootstrap_{i:03d}.json" for i in range(BOOTSTRAP_R)]
    null_paths = [res / "factor_permutation" / f"permutation_{i:03d}.npz" for i in range(PERMUTATION_R)]
    missing = [str(path) for path in bootstrap_paths + null_paths if not path.is_file()]
    if missing:
        raise RuntimeError(f"HSS factor finalize incomplete; missing={missing[:12]}")
    shape = tuple(observed["primary_abs"].shape[1:])
    frequency = np.zeros(int(np.prod(shape)), dtype=np.int64)
    for path in bootstrap_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("material_fingerprint") != expected_fingerprint:
            raise ValueError(f"bootstrap material fingerprint mismatch: {path}")
        frequency[np.asarray(payload["top_cells"], dtype=np.int64)] += 1
    stability = frequency.reshape(shape) / float(BOOTSTRAP_R)
    null = []
    expected_factor_names = observed["feature_names"][observed["hss_indices"]].tolist()
    for path in null_paths:
        with np.load(path, allow_pickle=False) as data:
            primary_features = np.asarray(data["mean_abs_ih"], dtype=np.float32)
            if data["environment_feature_names"].astype(str).tolist() != expected_factor_names:
                raise ValueError(f"null factor order mismatch: {path}")
            if data["material_fingerprint"].astype(str).item() != expected_fingerprint:
                raise ValueError(f"null material fingerprint mismatch: {path}")
        if primary_features.shape != shape:
            raise ValueError(f"null lattice {path} has {primary_features.shape}, expected {shape}")
        null.append(primary_features)
    null_array = np.stack(null, axis=0)
    obs = observed["primary_abs"].mean(axis=0)
    p = (1.0 + (null_array >= obs[None, :, :]).sum(axis=0)) / (PERMUTATION_R + 1.0)
    strength = np.zeros(obs.size, dtype=bool)
    strength[np.asarray(grid["strength_cells"], dtype=np.int64)] = True
    strength = strength.reshape(obs.shape)
    stable = stability >= STABILITY_THRESHOLD
    significant = p < CELLWISE_ALPHA
    passed = strength & stable & significant
    signed = observed["primary_signed"].mean(axis=0)
    factor_names = observed["feature_names"][observed["hss_indices"]]
    rows = []
    for i, snp_index in enumerate(observed["select_idx"]):
        for j, factor in enumerate(factor_names):
            rows.append({
                "snp_position": i, "snp_index": int(snp_index),
                "environment_factor_position": j,
                "environment_factor_index": int(observed["hss_indices"][j]),
                "environment_factor": str(factor),
                "material_mean_abs_ih": float(obs[i, j]),
                "material_mean_signed_ih": float(signed[i, j]),
                "strength_top5pct": bool(strength[i, j]),
                "bootstrap_frequency": float(stability[i, j]),
                "stability_pass": bool(stable[i, j]),
                "cellwise_permutation_p": float(p[i, j]),
                "cellwise_permutation_pass": bool(significant[i, j]),
                "pass_all": bool(passed[i, j]),
            })
    table = pd.DataFrame(rows)
    metadata_path = res / "top100_GradientSHAP.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    metadata = pd.read_csv(metadata_path, low_memory=False)
    metadata = metadata.drop(columns=[
        c for c in (
            "shap_rank", "mean_abs_shap", "mean_shap",
            "snp_position", "environment_factor_position",
        ) if c in metadata.columns
    ])
    metadata = metadata.drop_duplicates("snp_index")
    table = table.merge(metadata, on="snp_index", how="left", validate="many_to_one")
    table.to_csv(res / "HSSI_factor_all_cells.csv", index=False)
    candidates = table.loc[table["pass_all"]].copy()
    candidates.to_csv(res / "HSSI_factor_candidates.csv", index=False)
    pd.DataFrame({
        "replicate": np.arange(PERMUTATION_R, dtype=np.int64),
        "phenotype_permutation_seed": SEED + np.arange(PERMUTATION_R, dtype=np.int64),
        "model_seed": np.full(PERMUTATION_R, SEED, dtype=np.int64),
        "prior_algorithm_seed": np.full(PERMUTATION_R, SEED, dtype=np.int64),
    }).to_csv(res / "factor_permutation_replicates.csv", index=False)
    payload = {
        "task": task,
        "n_cells": int(obs.size),
        "n_candidates": int(passed.sum()),
        "high_strength": "top 5 percent material-balanced mean absolute IH",
        "stable": "material-cluster bootstrap frequency >=0.95",
        "significant": "cellwise within-environment phenotype-permutation p<0.05",
        "bootstrap_replicates": BOOTSTRAP_R,
        "permutation_replicates": PERMUTATION_R,
        "maxT_used": False,
        "FWER_claim": False,
        "random_seed_model": SEED,
        "minimum_possible_p": 1.0 / (PERMUTATION_R + 1.0),
        "p_lt_0.05_max_null_exceedances": 4,
    }
    write_json(res / "HSSI_factor_audit.json", payload)
    print(json.dumps(json_safe(payload), indent=2, ensure_ascii=False))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--task", choices=("g2f_ft", "fip_hgr"), required=True)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("grid", "bootstrap", "permutation", "finalize"), required=True)
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--quadrature-points", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    root = (args.root or fig5_root()).resolve()
    res = (args.results_dir or results_dir(args.task, root)).resolve()
    if args.mode == "grid":
        mode_grid(args.task, res)
    elif args.mode == "bootstrap":
        mode_bootstrap(args.task, res, args.replicate)
    elif args.mode == "permutation":
        mode_permutation(
            args.task, root, res, args.replicate,
            args.epochs, args.quadrature_points, args.batch_size,
        )
    else:
        mode_finalize(args.task, res)


if __name__ == "__main__":
    main()
