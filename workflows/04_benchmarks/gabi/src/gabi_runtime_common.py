#!/usr/bin/env python3
"""Unified server runtime: one manifest/split/preprocessing contract for all models."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

SEED = 3407
PARTITIONS = ("train", "validation", "test")
MODEL_ENUM = {
    "exgep": "EXGEP-style-Dosage",
    "geformer": "GEFormer-inspired-Dosage",
    "v21": "V21-Dosage-10Cells-EnvGen",
}
ENVIRONMENT_FEATURES = None  # discovered dynamically from the task environment CSV


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_sha256(values: Iterable[Any]) -> str:
    return hashlib.sha256("\n".join(map(str, values)).encode("utf-8")).hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def dependency_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {"python": sys.version}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "lightgbm", "xgboost"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def resolve_project_root(manifest: Path) -> Path:
    manifest = manifest.resolve()
    # Fig2/Fig3 package manifest lives in <root>/manifests/.
    if manifest.parent.name == "manifests":
        return manifest.parent.parent
    for candidate in [manifest.parent, *manifest.parents]:
        if (candidate / "data" / "gabi" / "genotype" / "gabi372_fip16815_dosage.npy").is_file():
            return candidate
    raise FileNotFoundError(f"Cannot resolve Fig2/Fig3 project root from manifest {manifest}")


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


@dataclass
class PreparedTask:
    task: dict[str, Any]
    root: Path
    frames: dict[str, pd.DataFrame]
    material_rows: dict[str, np.ndarray]
    genotype_raw: np.ndarray
    genotype_standardized: np.ndarray
    genotype_mean: np.ndarray
    genotype_std: np.ndarray
    environment_x: dict[str, np.ndarray]
    target_raw: dict[str, np.ndarray]
    target_standardized: dict[str, np.ndarray]
    target_mean: float
    target_std: float
    preprocessing_audit: dict[str, Any]
    split_audit: dict[str, Any]
    genotype_audit: dict[str, Any]
    environment_audit: dict[str, Any]
    smoke: bool


def select_task(manifest_path: Path, task_id: str | int) -> tuple[dict[str, Any], Path]:
    manifest = pd.read_csv(manifest_path, low_memory=False)
    selected = manifest[manifest["task_id"].astype(str) == str(task_id)]
    if len(selected) != 1:
        raise ValueError(f"task-id {task_id!r} matched {len(selected)} manifest rows")
    record = selected.iloc[0].to_dict()
    if not bool_value(record["available"]):
        raise RuntimeError(f"Task is unavailable: {record.get('unavailable_reason', '')}")
    return record, resolve_project_root(manifest_path)


def deterministic_cap(frame: pd.DataFrame, maximum: int | None, seed: int) -> pd.DataFrame:
    if maximum is None or maximum <= 0 or len(frame) <= maximum:
        return frame.copy()
    keyed = frame.assign(
        _smoke_key=frame["record_id"].astype(str).map(
            lambda value: hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest()
        )
    )
    return (
        keyed.sort_values("_smoke_key", kind="mergesort")
        .head(maximum)
        .drop(columns="_smoke_key")
        .copy()
    )


def fit_genotype_preprocessor(matrix: np.ndarray, training_material_rows: np.ndarray) -> dict[str, Any]:
    unique_rows = np.unique(training_material_rows.astype(int))
    train = np.asarray(matrix[unique_rows], dtype=np.float32)
    finite = np.isfinite(train)
    observed = finite.sum(axis=0)
    sums = np.where(finite, train, 0.0).sum(axis=0, dtype=np.float64)
    means = np.divide(sums, observed, out=np.zeros(train.shape[1]), where=observed > 0).astype(np.float32)
    filled = np.where(finite, train, means[None, :])
    scales = filled.std(axis=0, ddof=0).astype(np.float32)
    zero = ~np.isfinite(scales) | (scales <= 1e-8)
    scales[zero] = 1.0
    return {
        "means": means,
        "scales": scales,
        "observed_counts": observed.astype(np.int64),
        "unique_training_material_rows": unique_rows,
        "all_missing_snp_count": int((observed == 0).sum()),
        "zero_variance_snp_count": int(zero.sum()),
    }


def transform_genotype(matrix: np.ndarray, fitted: dict[str, Any]) -> np.ndarray:
    means = fitted["means"]
    scales = fitted["scales"]
    filled = np.where(np.isfinite(matrix), matrix, means[None, :])
    transformed = (filled - means[None, :]) / scales[None, :]
    if not np.isfinite(transformed).all():
        raise ValueError("Train-fitted genotype transformation produced non-finite values")
    return transformed.astype(np.float32, copy=False)


def choose_environment_features(environment: pd.DataFrame) -> list[str]:
    excluded = {
        "environment_id", "yearsite_uid", "env", "environment", "site", "location",
        "country", "year", "record_id", "trait", "target_raw", "target_unit",
        "material_id", "numeric_feature_signature",
    }
    features = []
    for column in environment.columns:
        if column.lower() in excluded:
            continue
        values = pd.to_numeric(environment[column], errors="coerce")
        if values.notna().any():
            features.append(column)
    return features


def fit_environment_preprocessor(environment: pd.DataFrame, training_ids: list[str]) -> dict[str, Any]:
    environment = environment.copy()
    if "environment_id" not in environment.columns:
        for candidate in ("yearsite_uid", "Env", "env", "environment"):
            if candidate in environment.columns:
                environment = environment.rename(columns={candidate: "environment_id"})
                break
    environment["environment_id"] = environment["environment_id"].astype(str)
    indexed = environment.set_index("environment_id", drop=False)
    ids = list(dict.fromkeys(map(str, training_ids)))
    missing = sorted(set(ids) - set(indexed.index.astype(str)))
    if missing:
        raise ValueError(f"Training environment features missing IDs: {missing}")
    candidates = choose_environment_features(environment)
    if len(candidates) <= 3:
        raise ValueError(
            f"Refusing old/underspecified GABI environment table: only {len(candidates)} numeric features {candidates}. "
            "Build env_inputs/gabi_environment_features_fig23.csv from the recovered official weather data first."
        )
    retained, dropped_all_missing, dropped_constant = [], [], []
    medians, means, scales = {}, [], []
    for column in candidates:
        values = pd.to_numeric(indexed.loc[ids, column], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            dropped_all_missing.append(column); continue
        median = float(np.median(values[finite])); filled = np.where(finite, values, median)
        scale = float(filled.std(ddof=0))
        if not math.isfinite(scale) or scale <= 1e-12:
            dropped_constant.append(column); continue
        retained.append(column); medians[column] = median; means.append(float(filled.mean())); scales.append(scale)
    if not retained:
        raise ValueError("No GABI environment feature remains after train-only filtering")
    return {
        "retained": retained, "candidates": candidates,
        "dropped_all_missing": dropped_all_missing, "dropped_constant": dropped_constant,
        "medians": medians, "means": np.asarray(means, dtype=np.float32),
        "scales": np.asarray(scales, dtype=np.float32), "training_environment_ids": ids,
        "indexed": indexed,
    }


def transform_environment_rows(frame: pd.DataFrame, environment: pd.DataFrame, fitted: dict[str, Any]) -> np.ndarray:
    indexed = fitted["indexed"]
    records = []
    for environment_id in frame["environment_id"].astype(str):
        if environment_id not in indexed.index:
            raise ValueError(f"Environment feature row missing: {environment_id}")
        row = indexed.loc[environment_id]
        records.append([
            float(pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0])
            if pd.notna(row[column]) else fitted["medians"][column]
            for column in fitted["retained"]
        ])
    values = np.asarray(records, dtype=np.float32)
    for j, column in enumerate(fitted["retained"]):
        bad = ~np.isfinite(values[:, j])
        if bad.any(): values[bad, j] = fitted["medians"][column]
    values = (values - fitted["means"][None, :]) / fitted["scales"][None, :]
    if not np.isfinite(values).all():
        raise ValueError("Environment transformation produced non-finite values")
    return values


def prepare_task(
    manifest_path: Path,
    task_id: str | int,
    *,
    smoke: bool,
    smoke_max_snps: int = 512,
    smoke_max_train_rows: int = 128,
    smoke_max_eval_rows: int = 64,
    seed: int = SEED,
) -> PreparedTask:
    task, root = select_task(manifest_path, task_id)
    frames: dict[str, pd.DataFrame] = {}
    for partition in PARTITIONS:
        path = root / str(task[f"{partition}_csv"])
        frame = pd.read_csv(path, low_memory=False)
        if frame["record_id"].duplicated().any():
            raise ValueError(f"Duplicate record_id in {path}")
        maximum = smoke_max_train_rows if partition == "train" else smoke_max_eval_rows
        frames[partition] = deterministic_cap(frame, maximum if smoke else None, seed + len(partition))
    matrix_path = root / str(task["genotype_matrix"])
    matrix_full = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    if matrix_full.shape != (372, 16815):
        raise ValueError(f"Genotype matrix contract mismatch: {matrix_full.shape}")
    n_snps = min(smoke_max_snps, matrix_full.shape[1]) if smoke else matrix_full.shape[1]
    matrix = np.asarray(matrix_full[:, :n_snps], dtype=np.float32)
    material_index = pd.read_csv(root / "data" / "gabi" / "genotype" / "gabi372_material_index.csv")
    mapping = dict(
        zip(material_index["gabi_material_id"].astype(str), material_index["genotype_row_index"].astype(int))
    )
    material_rows: dict[str, np.ndarray] = {}
    for partition, frame in frames.items():
        unknown = sorted(set(frame["material_id"].astype(str)) - set(mapping))
        if unknown:
            raise ValueError(f"Unknown genotype IDs in {partition}: {unknown[:10]}")
        material_rows[partition] = frame["material_id"].astype(str).map(mapping).to_numpy(dtype=np.int64)
    genotype_fit = fit_genotype_preprocessor(matrix, material_rows["train"])
    standardized = transform_genotype(matrix, genotype_fit)
    environment = pd.read_csv(root / str(task["environment_feature_file"]), low_memory=False)
    env_fit = fit_environment_preprocessor(environment, frames["train"]["environment_id"].astype(str).tolist())
    environment_x = {
        partition: transform_environment_rows(frame, environment, env_fit)
        for partition, frame in frames.items()
    }
    target_raw = {
        partition: pd.to_numeric(frame[str(task["target_column"])], errors="raise").to_numpy(dtype=np.float32)
        for partition, frame in frames.items()
    }
    target_mean = float(target_raw["train"].mean())
    target_std = float(target_raw["train"].std(ddof=0))
    if not math.isfinite(target_std) or target_std <= 1e-12:
        raise ValueError("Training target has no finite variance")
    target_standardized = {
        partition: ((values - target_mean) / target_std).astype(np.float32)
        for partition, values in target_raw.items()
    }
    split_audit_path = (root / str(task["train_csv"])).parent / "split_audit.json"
    split_audit = json.loads(split_audit_path.read_text(encoding="utf-8"))
    preprocessing = {
        "fit_scope": "task training partition only",
        "smoke_subset": smoke,
        "dry_run_only_not_for_model_selection": smoke,
        "genotype": {
            "n_snps": n_snps,
            "fit_unique_material_count": int(len(genotype_fit["unique_training_material_rows"])),
            "fit_material_row_sha256": sequence_sha256(genotype_fit["unique_training_material_rows"]),
            "all_missing_snp_count": genotype_fit["all_missing_snp_count"],
            "zero_variance_snp_count": genotype_fit["zero_variance_snp_count"],
            "validation_or_test_used_for_fit": False,
        },
        "environment": {
            "candidate_features": env_fit["candidates"],
            "retained_features": env_fit["retained"],
            "dropped_all_missing": env_fit["dropped_all_missing"],
            "dropped_constant": env_fit["dropped_constant"],
            "training_environment_ids": env_fit["training_environment_ids"],
            "validation_or_test_used_for_fit": False,
        },
        "target": {
            "mean": target_mean,
            "std": target_std,
            "unit": task.get("target_unit", ""),
            "fit_record_id_sha256": sequence_sha256(sorted(frames["train"]["record_id"].astype(str))),
            "validation_or_test_used_for_fit": False,
        },
    }
    genotype_audit = {
        "public_matrix": str(matrix_path),
        "public_matrix_sha256": sha256_file(matrix_path),
        "public_shape": list(matrix_full.shape),
        "effective_shape": list(matrix.shape),
        "raw_missing_calls": int((~np.isfinite(matrix)).sum()),
        "imputation_fit_scope": "unique task training materials only",
        "dosage_definition": "0=allele_1 homozygote; 1=heterozygote; 2=allele_2 homozygote",
    }
    environment_audit = {
        "schema_level": "C_GABI_specific",
        "raw_file": str(root / str(task["environment_feature_file"])),
        "model_features": env_fit["retained"],
        "environment_id_used_as_feature": False,
        "phenotype_statistics_used": False,
        "fit_scope": "task training environments only",
    }
    return PreparedTask(
        task=task,
        root=root,
        frames=frames,
        material_rows=material_rows,
        genotype_raw=matrix,
        genotype_standardized=standardized,
        genotype_mean=genotype_fit["means"],
        genotype_std=genotype_fit["scales"],
        environment_x=environment_x,
        target_raw=target_raw,
        target_standardized=target_standardized,
        target_mean=target_mean,
        target_std=target_std,
        preprocessing_audit=preprocessing,
        split_audit=split_audit,
        genotype_audit=genotype_audit,
        environment_audit=environment_audit,
        smoke=smoke,
    )


def regression_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    finite = np.isfinite(observed) & np.isfinite(predicted)
    observed, predicted = observed[finite], predicted[finite]
    n = len(observed)
    if not n:
        return {"n": 0, "pcc": np.nan, "spearman": np.nan, "rmse": np.nan, "mae": np.nan, "r2": np.nan}
    error = predicted - observed
    pcc = float(np.corrcoef(observed, predicted)[0, 1]) if n >= 2 and observed.std() > 0 and predicted.std() > 0 else np.nan
    ranks_observed = pd.Series(observed).rank(method="average").to_numpy()
    ranks_predicted = pd.Series(predicted).rank(method="average").to_numpy()
    spearman = float(np.corrcoef(ranks_observed, ranks_predicted)[0, 1]) if n >= 2 and ranks_observed.std() > 0 and ranks_predicted.std() > 0 else np.nan
    denominator = float(((observed - observed.mean()) ** 2).sum())
    return {
        "n": n,
        "pcc": pcc,
        "spearman": spearman,
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(1 - (error**2).sum() / denominator) if denominator > 0 else np.nan,
    }


def prediction_frame(data: PreparedTask, partition: str, predicted: np.ndarray, model_name: str) -> pd.DataFrame:
    frame = data.frames[partition][
        ["record_id", "material_id", "environment_id", "trait", "target_raw", "target_unit"]
    ].copy()
    frame["predicted"] = np.asarray(predicted, dtype=float)
    frame["residual"] = frame["predicted"] - frame["target_raw"]
    frame["partition"] = partition
    frame["model"] = model_name
    frame["dry_run_only_not_for_model_selection"] = data.smoke
    return frame


def prepare_output_dir(data: PreparedTask, model_slug: str, output_root: Path, force: bool) -> tuple[Path, bool]:
    task = data.task
    output = (
        output_root / str(task.get("figure", "FigX")).lower() / str(task.get("panel", "X")).lower()
        / model_slug / str(task["trait"]) / str(task["scenario_family"])
        / str(task["model_task_key"]) / f"seed{task['seed']}"
    )
    complete = output / "COMPLETE"
    if complete.is_file() and not force:
        return output, True
    if output.exists() and force:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    return output, False


def finalize_outputs(
    data: PreparedTask,
    output: Path,
    model_name: str,
    model_config: dict[str, Any],
    validation_predicted: np.ndarray,
    test_predicted: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validation_metrics = regression_metrics(data.target_raw["validation"], validation_predicted)
    test_metrics = regression_metrics(data.target_raw["test"], test_predicted)
    prediction_frame(data, "validation", validation_predicted, model_name).to_csv(
        output / "predictions_validation.csv", index=False
    )
    prediction_frame(data, "test", test_predicted, model_name).to_csv(
        output / "predictions_test.csv", index=False
    )
    metrics = {
        "task_id": data.task["task_id"],
        "trait": data.task["trait"],
        "scenario": data.task["scenario"],
        "heldout_environment": data.task.get("target_environment", data.task.get("heldout_environment", "")),
        "heldout_genotype_fold": data.task.get("heldout_genotype_fold", ""),
        "model": model_name,
        "seed": data.task["seed"],
        "validation": validation_metrics,
        "test": test_metrics,
        "primary_task_metric": "test PCC; macro summaries are computed across atomic split tasks",
        "target_unit": data.task.get("target_unit", ""),
        "dry_run_only_not_for_model_selection": data.smoke,
        **(extra or {}),
    }
    write_json(output / "metrics.json", metrics)
    write_json(output / "split_audit.json", data.split_audit)
    write_json(output / "preprocessing_audit.json", data.preprocessing_audit)
    write_json(output / "environment_feature_audit.json", data.environment_audit)
    write_json(output / "genotype_audit.json", data.genotype_audit)
    write_json(output / "model_config.json", model_config)
    write_json(
        output / "dependency_hashes.json",
        {"versions": dependency_versions(), "runtime_common_sha256": sha256_file(Path(__file__))},
    )
    write_json(
        output / "COMPLETE",
        {"status": "complete", "dry_run_only_not_for_model_selection": data.smoke, "metrics_sha256": sha256_file(output / "metrics.json")},
    )
    return metrics
