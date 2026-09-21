#!/usr/bin/env python3
"""FIP HGR assembly for the all-data Fig5 interpretability refit.

Locked design: all 1,048 records / all 308 materials enter the optimization
loss. The validation and test CSVs are empty compatibility files; neither is
used to select the explanatory checkpoint.

SNP/environment preprocessing, phenotype standardization and phenotype-derived
G/GxE prior weights are fitted on all 1,048 records. All records also remain
available for post-training attribution.

Outputs (data/fip_hgr_full/)
  split/train.csv, split/validation.csv, split/test.csv, split/split_summary.json
  weights/g_weight.npy, gxe_weight.npy (+ marginal-scan audit files)
  env_features.npz (per-environment vectors), env_ref.npy, env_ids.json
  dosage_standardized.npz, dosage_missing_mask.npz, dosage_mean.npy,
  dosage_std.npy, dosage.memmap
  samples.csv (attribution frame), snp_index path record, prepare_audit.json

The G/GxE prior weights are computed on all rows by reusing the vendored
``compute_trainonly_gwas_weights`` (the FIP dosage matrix is staged as a small
memmap for that function).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attribution_common import SEED, fig5_root, write_json
from environment_contract import FIP_ENV_FEATURES, validate_environment_contract

WHEAT_PREP = ROOT / "external_inputs/wheat_preparation"
DEFAULT_MASTER = WHEAT_PREP / "server_ready/training_master_height_max_growth_rate.csv"
DEFAULT_DOSAGE_NPZ = WHEAT_PREP / "server_ready/genotype_mapped_only/genotype_allele2_count.npz"
DEFAULT_SNP_INDEX = WHEAT_PREP / "server_ready/genotype_mapped_only/snp_index.csv"
DEFAULT_ENV_CSV = WHEAT_PREP / "server_ready/environment_features_raw.csv"
DEFAULT_ENV_SCHEMA = WHEAT_PREP / "server_ready/environment_feature_schema.json"

REQUIRED_SPLIT_COLUMNS = [
    "sample_id", "material_id", "environment_id", "trait", "phenotype",
    "scenario", "fold", "partition", "task_id", "seed",
]
TRAIT = "height_max_growth_rate"
SCENARIO = "joint_holdout"
SPLIT_TASK_ID = "height_max_growth_rate_full_seed3407"
EXPECTED_RECORDS = 1048
EXPECTED_MATERIALS = 308
EXPECTED_ENVS = 7
EXPECTED_MASTER_SHA256 = "417df95a4fa0c0af68727a7d500f7c135eee3e9b5dc9ab073bb3fe57071fdb85"

MATERIAL_CANDIDATES = ["material_id", "genotype", "line", "variety", "Material"]
ENV_CANDIDATES = ["environment_id", "Env", "env", "Environment"]
PHENO_CANDIDATES = ["height_max_growth_rate", "HGR", "phenotype", "trait_value", "value", "target"]


def detect_column(frame: pd.DataFrame, candidates: list[str]) -> str:
    exact = {str(c): c for c in frame.columns}
    lower = {str(c).lower(): c for c in frame.columns}
    for name in candidates:
        if name in exact:
            return exact[name]
        if name.lower() in lower:
            return lower[name.lower()]
    raise ValueError(f"None of the candidate columns {candidates} found in {list(frame.columns)}")


def phenotype_spread_smoke_sample(
    frame: pd.DataFrame, env_col: str, target_col: str, n_rows: int,
) -> pd.DataFrame:
    """Balanced smoke sample spanning each retained environment's phenotype range."""
    working = frame.copy()
    working[target_col] = pd.to_numeric(working[target_col], errors="coerce")
    working = working.loc[working[target_col].notna()].copy()
    n_rows = min(int(n_rows), len(working))
    stats = working.groupby(env_col, sort=True)[target_col].agg(["count", "nunique", "var"])
    eligible = stats.loc[(stats["count"] >= 4) & (stats["nunique"] >= 3)].copy()
    if len(eligible) < 2:
        raise ValueError("smoke sampling requires >=2 environments with phenotype variation")
    n_env = min(len(eligible), 7, max(2, n_rows // 20))
    chosen_envs = eligible.sort_values(["var", "count"], ascending=False).head(n_env).index.tolist()
    base, remainder = divmod(n_rows, n_env)
    chunks = []
    for position, env in enumerate(chosen_envs):
        group = working.loc[working[env_col].eq(env)].sort_values(target_col, kind="stable")
        quota = min(len(group), base + (1 if position < remainder else 0))
        spread = np.linspace(0, len(group) - 1, num=quota).round().astype(int)
        chunks.append(group.iloc[np.unique(spread)])
    sampled = pd.concat(chunks, ignore_index=False)
    if len(sampled) != n_rows:
        raise RuntimeError(f"phenotype-spread smoke sample has {len(sampled)} rows, expected {n_rows}")
    return sampled.sort_index().reset_index(drop=True)


def build_frames(master: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    material_col = detect_column(master, MATERIAL_CANDIDATES)
    env_col = detect_column(master, ENV_CANDIDATES)
    pheno_col = detect_column(master, PHENO_CANDIDATES)
    audit: dict[str, Any] = {
        "material_col": material_col,
        "env_col": env_col,
        "pheno_col": pheno_col,
        "rows": int(len(master)),
    }
    master = master.copy()
    master[pheno_col] = pd.to_numeric(master[pheno_col], errors="coerce")
    master = master[master[pheno_col].notna()].copy().reset_index(drop=True)
    audit["rows_after_phenotype_filter"] = int(len(master))
    if len(master) == 0:
        raise ValueError("FIP HGR master has no usable phenotype rows")

    sample_ids = (
        master[material_col].astype(str) + "::" + master[env_col].astype(str)
    ).to_numpy()
    if len(set(sample_ids.tolist())) != len(sample_ids):
        raise ValueError("sample_id (material x environment) is not unique")

    def frame(partition: str, mask: np.ndarray | None) -> pd.DataFrame:
        sub = master if mask is None else master.loc[mask]
        result = pd.DataFrame(
            {
                "sample_id": sample_ids if mask is None else sample_ids[mask],
                "material_id": sub[material_col].astype(str).to_numpy(),
                "environment_id": sub[env_col].astype(str).to_numpy(),
                "trait": TRAIT,
                "phenotype": sub[pheno_col].to_numpy(dtype=float),
                "scenario": SCENARIO,
                "fold": "0",
                "partition": partition,
                "task_id": SPLIT_TASK_ID,
                "seed": str(SEED),
            }
        )
        return result.reset_index(drop=True)

    full = frame("full_train", None)
    train = full.copy()
    validation = full.iloc[0:0].copy()
    validation["partition"] = "validation_unused"
    test = frame("test", np.zeros(len(master), dtype=bool))
    frames = {"train": train, "validation": validation, "test": test, "full": full}
    audit["split"] = {
        "seed": int(SEED),
        "n_genotypes": int(master[material_col].astype(str).nunique()),
        "n_validation_genotypes": 0,
        "train_records": int(len(train)),
        "validation_records": 0,
        "test_records": int(len(test)),
        "train_materials": int(train["material_id"].nunique()),
        "validation_materials": 0,
        "train_environments": int(train["environment_id"].nunique()),
        "validation_environments": 0,
        "material_overlap": 0,
        "design_note": "all 1,048 records are training rows; validation and test are empty compatibility files",
    }
    return frames, audit


def compute_fip_weights(
    dosage: np.ndarray,
    material_rows: np.ndarray,
    y: np.ndarray,
    env_labels: np.ndarray,
    weights_dir: Path,
    seed: int,
    chunk_size: int,
    force_recompute: bool,
) -> dict[str, Any]:
    """Stage dosage and reuse the vendored fixed-environment marginal scan.

    The legacy helper name is retained for compatibility; no kinship LMM is fit.
    """
    weights_dir = Path(weights_dir)
    out_dir = weights_dir.parent
    # The production prepare command creates its output directory before calling
    # this helper, but phenotype-permutation refits stage weights in fresh directories.
    # Create both levels before opening the writable memmap so every caller has
    # the same safe staging contract.
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    memmap_path = out_dir / "dosage.memmap"
    if not memmap_path.is_file():
        mm = np.memmap(memmap_path, dtype=np.float32, mode="w+", shape=dosage.shape)
        mm[:] = np.asarray(dosage, dtype=np.float32)
        mm.flush()

    trainer_path = ROOT / "vendor/fip_prior_weights.py"
    spec = importlib.util.spec_from_file_location("fig5_fip_trainer_weights", trainer_path)
    if spec is None or spec.loader is None:
        raise ImportError(trainer_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    g_weight, gxe_weight, g_info, gxe_info, audit = module.compute_trainonly_gwas_weights(
        memmap_path=memmap_path,
        memmap_shape=tuple(int(x) for x in dosage.shape),
        train_snp_rows=material_rows,
        train_y=y,
        train_env_labels=env_labels,
        output_dir=weights_dir,
        chunk_size=chunk_size,
        n_pcs=3,
        pc_snps=5000,
        max_rows=0,
        clip=12.0,
        percentile=95.0,
        seed=seed,
        force_recompute=force_recompute,
    )
    return {
        "g_weight": g_weight,
        "gxe_weight": gxe_weight,
        "g_info": g_info,
        "gxe_info": gxe_info,
        "audit": audit,
    }


def compute_env_vectors(train_env_ids: list[str], env_csv: Path, schema_path: Path) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Use the package-local copy of the wheat environment preprocessor."""
    from preprocessing_fip import (
        fit_environment_preprocessor,
        transform_environment,
    )

    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    candidate_features = list(schema.get("numeric_feature_columns", []))
    environment_frame = pd.read_csv(env_csv, low_memory=False)
    environment_fit = fit_environment_preprocessor(
        environment_frame, candidate_features, train_env_ids
    )
    environment_all, environment_ids = transform_environment(environment_frame, environment_fit)
    lookup = {str(environment_ids[i]): environment_all[i] for i in range(len(environment_ids))}
    env_ids = list(dict.fromkeys(str(x) for x in train_env_ids))
    vectors = np.stack([lookup[e] for e in env_ids]).astype(np.float32)
    ref = vectors.mean(axis=0).astype(np.float32)
    info = {
        "env_csv": str(Path(env_csv).resolve()),
        "schema_path": str(Path(schema_path).resolve()),
        "retained_features": list(environment_fit.get("retained_features", [])),
        "fit_scope": environment_fit.get("fit_scope"),
        "train_environment_ids": list(environment_fit.get("train_environment_ids", [])),
        "env_dim": int(vectors.shape[1]),
        "env_ids": env_ids,
    }
    return vectors, ref, env_ids, info


def compute_genotype_standardization(dosage: np.ndarray, train_material_rows: np.ndarray) -> dict[str, Any]:
    """Use the package-local copy of the wheat genotype preprocessor."""
    from preprocessing_fip import (
        fit_genotype_preprocessor,
        transform_genotype,
    )

    genotype_fit = fit_genotype_preprocessor(dosage, train_material_rows)
    standardized = transform_genotype(dosage, genotype_fit)
    if not np.isfinite(standardized).all():
        raise RuntimeError("FIP dosage transform produced NaN/Inf")
    return {
        "standardized": standardized.astype(np.float32),
        "mean": np.asarray(genotype_fit["means"], dtype=np.float32),
        "std": np.asarray(genotype_fit["scales"], dtype=np.float32),
        "fit": genotype_fit,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--dosage-npz", type=Path, default=DEFAULT_DOSAGE_NPZ)
    parser.add_argument("--snp-index-csv", type=Path, default=DEFAULT_SNP_INDEX)
    parser.add_argument("--environment-csv", type=Path, default=DEFAULT_ENV_CSV)
    parser.add_argument("--environment-schema-json", type=Path, default=DEFAULT_ENV_SCHEMA)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument(
        "--smoke-rows", type=int, default=0,
        help="0=full; >0 uses an environment-balanced phenotype-range sample (smoke)",
    )
    args = parser.parse_args()

    root = (args.root or fig5_root()).resolve()
    out_dir = (args.output_dir or root / "data" / "fip_hgr_full").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    master_path = Path(args.master).resolve()
    master_sha256 = hashlib.sha256(master_path.read_bytes()).hexdigest()
    master = pd.read_csv(master_path, low_memory=False)
    if args.smoke_rows:
        env_col_hint = detect_column(master, ENV_CANDIDATES)
        pheno_col_hint = detect_column(master, PHENO_CANDIDATES)
        master = phenotype_spread_smoke_sample(
            master, env_col_hint, pheno_col_hint, int(args.smoke_rows)
        )
    frames, audit = build_frames(master)
    if not args.smoke_rows:
        observed = {
            "records": int(len(frames["full"])),
            "materials": int(frames["full"]["material_id"].nunique()),
            "environments": int(frames["full"]["environment_id"].nunique()),
        }
        expected = {
            "records": EXPECTED_RECORDS,
            "materials": EXPECTED_MATERIALS,
            "environments": EXPECTED_ENVS,
        }
        audit["locked_profile"] = {
            "observed": observed,
            "expected": expected,
            "master_sha256_observed": master_sha256,
            "master_sha256_expected": EXPECTED_MASTER_SHA256,
        }
        if observed != expected or master_sha256 != EXPECTED_MASTER_SHA256:
            raise ValueError(
                f"FIP HGR input does not match the locked profile: "
                f"observed={observed}, expected={expected}, "
                f"sha256_observed={master_sha256}, "
                f"sha256_expected={EXPECTED_MASTER_SHA256}"
            )
    if audit["split"]["material_overlap"] != 0:
        raise RuntimeError("FIP train/validation material leakage detected")

    split_dir = out_dir / "split"
    split_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name in ("train", "validation", "test"):
        path = split_dir / f"{name}.csv"
        frames[name].to_csv(path, index=False)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(
        split_dir / "split_summary.json",
        {
            "task_id": SPLIT_TASK_ID,
            "trait": TRAIT,
            "scenario": SCENARIO,
            "seed": str(SEED),
            "design": "all-data fixed-epoch refit; validation/test compatibility files are empty",
            "file_sha256": hashes,
            "train": {
                "records": int(len(frames["train"])),
                "materials": int(frames["train"]["material_id"].nunique()),
                "environments": int(frames["train"]["environment_id"].nunique()),
            },
            "validation": {
                "records": int(len(frames["validation"])),
                "materials": int(frames["validation"]["material_id"].nunique()),
                "environments": int(frames["validation"]["environment_id"].nunique()),
            },
            "test": {
                "records": 0,
                "materials": 0,
                "environments": 0,
            },
        },
    )

    dosage_np = np.load(args.dosage_npz, allow_pickle=False)
    dosage = np.asarray(dosage_np["allele2_dosage"], dtype=np.float32)
    material_ids = [str(x) for x in dosage_np["material_ids"].tolist()]
    material_to_row = {value: i for i, value in enumerate(material_ids)}
    audit["dosage"] = {
        "path": str(Path(args.dosage_npz).resolve()),
        "shape": list(dosage.shape),
        "n_materials": int(len(material_ids)),
    }

    train_material_rows = np.asarray(
        [material_to_row[v] for v in frames["full"]["material_id"].astype(str)],
        dtype=np.int64,
    )
    all_material_rows = np.asarray(
        [material_to_row[v] for v in frames["full"]["material_id"].astype(str)],
        dtype=np.int64,
    )
    y_train = frames["full"]["phenotype"].to_numpy(dtype=np.float64)
    env_train_labels = frames["full"]["environment_id"].astype(str).to_numpy()
    y_all = frames["full"]["phenotype"].to_numpy(dtype=np.float64)
    env_all = frames["full"]["environment_id"].astype(str).to_numpy()

    weight_result = compute_fip_weights(
        dosage=dosage,
        material_rows=train_material_rows,
        y=y_train,
        env_labels=env_train_labels,
        weights_dir=out_dir / "weights",
        seed=args.seed,
        chunk_size=args.chunk_size,
        force_recompute=args.force_recompute,
    )
    audit["weights"] = {
        "g_info": weight_result["g_info"],
        "gxe_info": weight_result["gxe_info"],
        "gwas_audit": weight_result["audit"],
    }

    env_vecs, env_ref, env_ids, env_info = compute_env_vectors(
        list(dict.fromkeys(env_train_labels.tolist())),
        args.environment_csv,
        args.environment_schema_json,
    )
    # record-weighted reference environment (same convention as G2F)
    env_rows = frames["full"]["environment_id"].astype(str).map(
        {name: i for i, name in enumerate(env_ids)}
    ).to_numpy(dtype=np.int64)
    env_ref = env_vecs[env_rows].mean(axis=0).astype(np.float32)
    feature_names = list(env_info.get("retained_features", []))
    env_contract = validate_environment_contract(
        "fip_hgr", env_vecs, env_ids, feature_names,
    )
    np.savez(
        out_dir / "env_features.npz",
        vectors=env_vecs,
        env_ids=np.asarray(env_ids, dtype="U"),
        feature_names=np.asarray(feature_names, dtype="U"),
    )
    np.save(out_dir / "env_ref.npy", env_ref)
    write_json(out_dir / "env_ids.json", env_ids)
    audit["env"] = env_info
    audit["env"]["contract"] = env_contract

    unique_train_material_rows = np.unique(train_material_rows)
    # Preserve the pre-imputation missingness pattern.  The standardized
    # matrix contains all-data-mean-imputed values, which are intentionally valid
    # model inputs but are not observed biological dosage endpoints.  IG/IH
    # must keep these coordinates fixed at their imputed value rather than
    # integrate from raw dosage zero to the imputed mean.
    dosage_missing_mask = ~np.isfinite(dosage)
    geno = compute_genotype_standardization(dosage, unique_train_material_rows)
    np.savez(out_dir / "dosage_standardized.npz", dosage=geno["standardized"])
    np.savez_compressed(
        out_dir / "dosage_missing_mask.npz",
        missing_mask=dosage_missing_mask.astype(np.bool_),
    )
    np.save(out_dir / "dosage_mean.npy", geno["mean"])
    np.save(out_dir / "dosage_std.npy", geno["std"])
    audit["genotype_standardization"] = {
        "fit_scope": "unique train materials",
        "fit_materials": int(len(unique_train_material_rows)),
        "all_missing_snps": int(len(geno["fit"].get("all_missing_snp_indices", []))),
        "zero_variance_snps": int(len(geno["fit"].get("zero_variance_snp_indices", []))),
        "original_missing_cells": int(dosage_missing_mask.sum()),
        "missing_mask_file": str((out_dir / "dosage_missing_mask.npz").resolve()),
        "missing_attribution_policy": "input-equals-baseline; zero SHAP/IH for missing SNP cells",
    }
    audit["snp_index_csv"] = str(Path(args.snp_index_csv).resolve())
    audit["n_snps"] = int(dosage.shape[1])
    # the FIP trainer reads snp_index_csv from the data dir; stage a copy + ids
    import shutil

    shutil.copy2(args.snp_index_csv, out_dir / "snp_index.csv")
    np.save(out_dir / "material_ids.npy", np.asarray(material_ids, dtype=object), allow_pickle=True)

    samples = pd.DataFrame(
        {
            "sample_id": frames["full"]["sample_id"].astype(str).to_numpy(),
            "cluster_id": frames["full"]["material_id"].astype(str).to_numpy(),
            "material_id": frames["full"]["material_id"].astype(str).to_numpy(),
            "env_label": frames["full"]["environment_id"].astype(str).to_numpy(),
            "env_index": frames["full"]["environment_id"].astype(str).map(
                {name: i for i, name in enumerate(env_ids)}
            ).to_numpy(dtype=np.int64),
            "material_row": all_material_rows,
            "target": y_all,
            "partition": np.full(len(frames["full"]), "full_train", dtype=object),
        }
    )
    samples.to_csv(out_dir / "samples.csv", index=False)
    audit["samples_records"] = int(len(samples))
    audit["preprocessing_scope"] = {
        "genotype": "all 308 materials",
        "environment": "all 7 environments / all 1,048 records",
        "phenotype_derived_weights": "all 1,048 records",
    }
    audit["final_refit"] = {
        "design": "all records enter the optimization loss; no held-out test/validation",
        "n_training_records": int(len(frames["full"])),
        "n_training_materials": int(frames["full"]["material_id"].nunique()),
        "model_env_dim": len(FIP_ENV_FEATURES),
        "primary_hss_env_dim": len(FIP_ENV_FEATURES) - 1,
        "primary_hss_exclusion": "harvest_year",
    }

    write_json(out_dir / "prepare_audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"FIP HGR full assembly COMPLETE: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
