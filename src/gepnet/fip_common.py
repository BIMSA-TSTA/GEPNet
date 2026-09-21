"""Shared leakage-safe data/task contract for the four FIP wheat models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .paths import package_root


PACKAGE_ROOT = package_root()
PROJECT_ROOT = Path(os.environ.get("GEP_DATA_ROOT", str(PACKAGE_ROOT / "data"))).resolve()
BASELINE_DIR = PROJECT_ROOT / "wheat_preparation/nucleotide_baselines"
WHEAT_PREPARATION_DIR = BASELINE_DIR.parent
CV_SPLITS_ROOT = WHEAT_PREPARATION_DIR / "cv_splits"
DEFAULT_DOSAGE_NPZ = (
    WHEAT_PREPARATION_DIR
    / "server_ready/genotype_mapped_only/genotype_allele2_count.npz"
)
DEFAULT_CATEGORY_NPZ = (
    WHEAT_PREPARATION_DIR
    / "server_ready/genotype_mapped_only/genotype_category_id_strict.npz"
)
DEFAULT_SNP_INDEX = (
    WHEAT_PREPARATION_DIR / "server_ready/genotype_mapped_only/snp_index.csv"
)
DEFAULT_MATERIAL_INDEX = (
    WHEAT_PREPARATION_DIR / "server_ready/genotype_mapped_only/material_id_index.csv"
)
DEFAULT_ENVIRONMENT_CSV = (
    WHEAT_PREPARATION_DIR / "server_ready/environment_features_raw.csv"
)
DEFAULT_ENVIRONMENT_SCHEMA = (
    WHEAT_PREPARATION_DIR / "server_ready/environment_feature_schema.json"
)
DEFAULT_TASK_MANIFEST = PACKAGE_ROOT / "config/fip_task_manifest_with_height_max_growth_rate.csv"
GENERATOR_MANIFEST = CV_SPLITS_ROOT / "split_manifest.json"
OUTPUTS_ROOT = BASELINE_DIR / "outputs"

PARTITIONS = ("train", "validation", "test")
FORMAL_TRAITS = ("yield", "height", "protein", "spike_count_final", "height_max_growth_rate")
FORMAL_SCENARIOS = ("M1", "environment_holdout", "joint_holdout")
FORMAL_ENVIRONMENTS = (
    "FPWW012",
    "FPWW018",
    "FPWW022",
    "FPWW028",
    "FPWW032",
    "FPWW033",
)
FORMAL_ENVIRONMENTS_BY_TRAIT = {
    trait: FORMAL_ENVIRONMENTS for trait in FORMAL_TRAITS
}
CANONICAL_TASK_COUNT = 170
LEGACY_TASK_COUNT = 68
PAD_ID, UNKNOWN_ID, VOCAB_SIZE = 0, 11, 12

REQUIRED_SPLIT_COLUMNS = {
    "sample_id",
    "material_id",
    "environment_id",
    "trait",
    "phenotype",
    "scenario",
    "fold",
    "partition",
    "task_id",
    "seed",
}
MANIFEST_REQUIRED_COLUMNS = {
    "task_id",
    "split_task_id",
    "trait",
    "scenario",
    "target_environment",
    "fold",
    "split_dir",
    "output_key",
    "train_records",
    "validation_records",
    "test_records",
    "train_materials",
    "validation_materials",
    "test_materials",
    "train_environments",
    "validation_environments",
    "test_environments",
    "low_sample_test",
    "stability_flag",
    "available",
}
PREDICTION_COLUMNS = [
    "model_name",
    "task_id",
    "split_task_id",
    "trait",
    "scenario",
    "target_environment",
    "fold",
    "split_dir",
    "sample_id",
    "material_id",
    "environment_id",
    "observed",
    "predicted",
    "partition",
]


class UnavailableTaskError(RuntimeError):
    """Raised when training code attempts to load an unavailable candidate task."""


@dataclass(frozen=True)
class SplitTask:
    task_id: int
    trait: str
    scenario: str
    target_environment: str | None
    fold: int | None
    split_dir: Path
    output_key: str
    split_task_id: str
    available: bool = True
    low_sample_test: bool = False
    stability_flag: str = "standard"
    manifest_path: Path | None = None
    manifest_record: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def split_dir_relative(self) -> str:
        return project_relative_path(self.split_dir)


@dataclass(frozen=True)
class DosageMatrix:
    dosage: np.ndarray
    material_ids: np.ndarray
    marker_ids: np.ndarray
    material_to_row: dict[str, int]
    summary: dict[str, Any]


@dataclass(frozen=True)
class CategoryMatrix:
    category_id: np.ndarray
    material_ids: np.ndarray
    marker_ids: np.ndarray
    summary: dict[str, Any]


@dataclass
class PreparedModelData:
    task: SplitTask
    frames: dict[str, pd.DataFrame]
    dosage: DosageMatrix
    dosage_standardized: np.ndarray
    dosage_mean: np.ndarray
    dosage_std: np.ndarray
    category: CategoryMatrix | None
    material_rows: dict[str, np.ndarray]
    environment_x: dict[str, np.ndarray]
    environment_group_ids: dict[str, np.ndarray]
    phenotype: dict[str, np.ndarray]
    phenotype_standardized: dict[str, np.ndarray]
    phenotype_mean: float
    phenotype_std: float
    preprocessing_summary: dict[str, Any]
    input_mode: str
    data_source: str = "real"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_sha256(values: Sequence[Any]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Cannot read JSON {path}: {exc}") from exc


def dependency_versions() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for name in ("numpy", "pandas", "scipy", "sklearn", "torch", "lightgbm", "xgboost"):
        try:
            module = __import__(name)
            result[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:
            result[name] = f"unavailable: {type(exc).__name__}: {exc}"
    return result


def current_rss_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def project_relative_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path is outside PROJECT_ROOT: {resolved}") from exc


def resolve_project_path(path: Path | str) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def protected_file_candidates(relative_path: str | Path) -> list[tuple[str, Path]]:
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Protected path must be project-root relative: {relative}")
    return [
        ("project_root", PROJECT_ROOT / relative),
        (
            "adjacent_all_tasks_project",
            PROJECT_ROOT / "wheat_nucleotide_all_tasks_project" / relative,
        ),
        (
            "adjacent_latest_sync",
            PROJECT_ROOT / "wheat_nucleotide_all_models_server_latest_sync" / relative,
        ),
        (
            "adjacent_baseline_project",
            PROJECT_ROOT / "wheat_nucleotide_baseline_local_project" / relative,
        ),
    ]


def resolve_protected_file(
    relative_path: str | Path, *, return_audit: bool = False
) -> Path | tuple[Path, dict[str, Any]]:
    checked: list[str] = []
    selected_label: str | None = None
    selected_path: Path | None = None
    for label, candidate in protected_file_candidates(relative_path):
        resolved = candidate.resolve()
        checked.append(str(resolved))
        if resolved.is_file():
            selected_label, selected_path = label, resolved
            break
    if selected_path is None:
        raise FileNotFoundError(
            f"Protected file {relative_path} was not found; checked {checked}"
        )
    audit = {
        "relative_path": Path(relative_path).as_posix(),
        "resolution": selected_label,
        "resolved_path": str(selected_path),
        "checkedpaths": checked,
        "sha256": sha256_file(selected_path),
    }
    return (selected_path, audit) if return_audit else selected_path


def split_task_name(
    trait: str,
    scenario: str,
    target_environment: str | None,
    fold: int | None,
) -> str:
    scenario = "M1" if scenario.strip().lower() == "m1" else scenario.strip().lower()
    if scenario == "M1":
        if fold is None:
            raise ValueError("M1 requires fold")
        return f"{trait}_m1_fold_{fold:02d}"
    if scenario == "environment_holdout":
        if target_environment is None:
            raise ValueError("environment_holdout requires target_environment")
        return f"{trait}_environment_holdout_{target_environment}"
    if scenario == "joint_holdout":
        if target_environment is None or fold is None:
            raise ValueError("joint_holdout requires target_environment and fold")
        return f"{trait}_joint_holdout_{target_environment}_fold_{fold:02d}"
    raise ValueError(f"Unsupported scenario: {scenario}")


def expected_split_relative_dir(
    trait: str,
    scenario: str,
    target_environment: str | None,
    fold: int | None,
) -> Path:
    scenario = "M1" if scenario.strip().lower() == "m1" else scenario.strip().lower()
    if scenario == "M1" and fold is not None:
        return Path(trait) / "m1" / f"fold_{fold:02d}"
    if scenario == "environment_holdout" and target_environment is not None:
        return Path(trait) / "environment_holdout" / target_environment
    if scenario == "joint_holdout" and target_environment is not None and fold is not None:
        return Path(trait) / "joint_holdout" / target_environment / f"fold_{fold:02d}"
    raise ValueError(
        f"Invalid task components: {trait}/{scenario}/{target_environment}/{fold}"
    )


def expected_output_key(
    trait: str,
    scenario: str,
    target_environment: str | None,
    fold: int | None,
) -> str:
    return expected_split_relative_dir(
        trait, scenario, target_environment, fold
    ).as_posix()


def _optional_string(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    return None if not text or text.lower() in {"nan", "none", "null"} else text


def _optional_int(value: Any) -> int | None:
    text = _optional_string(value)
    return None if text is None else int(float(text))


def as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", "", "nan"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def load_task_manifest(path: Path = DEFAULT_TASK_MANIFEST) -> pd.DataFrame:
    path = Path(path)
    frame = pd.read_csv(path, keep_default_na=False)
    missing = sorted(MANIFEST_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Task manifest lacks columns: {missing}")
    if frame["task_id"].duplicated().any():
        raise ValueError("Task manifest contains duplicate task_id")
    ids = pd.to_numeric(frame["task_id"], errors="raise").astype(int).tolist()
    if ids != list(range(len(frame))):
        raise ValueError("Task manifest IDs are not consecutive in row order")
    if len(frame) != CANONICAL_TASK_COUNT:
        raise ValueError(
            f"Task manifest must contain {CANONICAL_TASK_COUNT} rows, got {len(frame)}"
        )
    expected_traits = [
        *(["yield"] * 34),
        *(["height"] * 34),
        *(["protein"] * 34),
        *(["spike_count_final"] * 34),
        *(["height_max_growth_rate"] * 34),
    ]
    if frame["trait"].astype(str).tolist() != expected_traits:
        raise ValueError("Task manifest trait blocks/order differ from the 170-row five-trait contract")
    return frame


def task_from_manifest_record(record: Mapping[str, Any], manifest_path: Path) -> SplitTask:
    trait = str(record["trait"])
    raw_scenario = str(record["scenario"]).strip()
    scenario = "M1" if raw_scenario.lower() == "m1" else raw_scenario.lower()
    target = _optional_string(record.get("target_environment"))
    fold = _optional_int(record.get("fold"))
    expected_name = split_task_name(trait, scenario, target, fold)
    split_name = _optional_string(record.get("split_task_id")) or expected_name
    if split_name != expected_name:
        raise ValueError(f"Manifest split_task_id mismatch: {split_name} != {expected_name}")
    relative = Path(str(record["split_dir"]))
    expected_relative = (
        Path("wheat_preparation/cv_splits")
        / expected_split_relative_dir(trait, scenario, target, fold)
    )
    if relative.as_posix() != expected_relative.as_posix():
        raise ValueError(
            f"Manifest split_dir mismatch: {relative.as_posix()} != {expected_relative.as_posix()}"
        )
    output_key = str(record["output_key"]).replace("\\", "/")
    expected_key = expected_output_key(trait, scenario, target, fold)
    if output_key != expected_key:
        raise ValueError(f"Manifest output_key mismatch: {output_key} != {expected_key}")
    available = as_bool(record["available"])
    low_sample = as_bool(record["low_sample_test"])
    expected_stability = (
        "unavailable"
        if not available
        else "unstable_small_n"
        if scenario == "joint_holdout" and low_sample
        else "standard"
    )
    stability = str(record["stability_flag"])
    if stability != expected_stability:
        raise ValueError(
            f"Manifest stability mismatch for {expected_name}: {stability}/{expected_stability}"
        )
    if low_sample and scenario != "joint_holdout":
        raise ValueError("Only joint_holdout may be unstable_small_n")
    return SplitTask(
        task_id=int(record["task_id"]),
        trait=trait,
        scenario=scenario,
        target_environment=target,
        fold=fold,
        split_dir=(PROJECT_ROOT / relative).resolve(),
        output_key=output_key,
        split_task_id=split_name,
        available=available,
        low_sample_test=low_sample,
        stability_flag=stability,
        manifest_path=Path(manifest_path).resolve(),
        manifest_record=dict(record),
    )


def task_from_manifest(
    task_id: int, manifest_path: Path = DEFAULT_TASK_MANIFEST
) -> SplitTask:
    frame = load_task_manifest(manifest_path)
    match = frame.loc[pd.to_numeric(frame["task_id"]).astype(int).eq(int(task_id))]
    if len(match) != 1:
        raise ValueError(f"Task ID {task_id} occurs {len(match)} times")
    return task_from_manifest_record(match.iloc[0].to_dict(), Path(manifest_path))


def infer_task_from_split_dir(split_dir: Path, *, task_id: int = -1) -> SplitTask:
    resolved = Path(split_dir).resolve()
    relative = resolved.relative_to(CV_SPLITS_ROOT.resolve())
    parts = relative.parts
    if len(parts) < 3:
        raise ValueError(f"Cannot infer task from {resolved}")
    trait, scenario = parts[0], parts[1].upper()
    target: str | None = None
    fold: int | None = None
    if scenario == "M1" and len(parts) == 3:
        fold = int(parts[2].split("_", 1)[1])
    elif scenario == "environment_holdout" and len(parts) == 3:
        target = parts[2]
    elif scenario == "joint_holdout" and len(parts) == 4:
        target, fold = parts[2], int(parts[3].split("_", 1)[1])
    else:
        raise ValueError(f"Noncanonical task directory: {resolved}")
    name = split_task_name(trait, scenario, target, fold)
    return SplitTask(
        task_id,
        trait,
        scenario,
        target,
        fold,
        resolved,
        expected_output_key(trait, scenario, target, fold),
        name,
    )


def add_task_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--task-manifest", type=Path)
    parser.add_argument("--trait", choices=FORMAL_TRAITS)
    parser.add_argument("--scenario", type=str.upper, choices=FORMAL_SCENARIOS)
    parser.add_argument("--target-environment", choices=FORMAL_ENVIRONMENTS)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--split-dir", type=Path)


def resolve_task_from_args(args: argparse.Namespace) -> SplitTask:
    if getattr(args, "task_id", None) is not None:
        return task_from_manifest(
            args.task_id, Path(getattr(args, "task_manifest", None) or DEFAULT_TASK_MANIFEST)
        )
    split_arg = getattr(args, "split_dir", None)
    if split_arg is not None:
        inferred = infer_task_from_split_dir(resolve_project_path(split_arg))
        if DEFAULT_TASK_MANIFEST.is_file():
            manifest = load_task_manifest(DEFAULT_TASK_MANIFEST)
            match = manifest.loc[manifest["split_task_id"].eq(inferred.split_task_id)]
            if len(match) == 1:
                return task_from_manifest_record(
                    match.iloc[0].to_dict(), DEFAULT_TASK_MANIFEST
                )
        return inferred
    trait = getattr(args, "trait", None)
    scenario = getattr(args, "scenario", None)
    if trait is None and scenario is None:
        return task_from_manifest(0, DEFAULT_TASK_MANIFEST)
    if trait is None or scenario is None:
        raise ValueError("Explicit task selection requires --trait and --scenario")
    target = getattr(args, "target_environment", None)
    fold = getattr(args, "fold", None)
    name = split_task_name(trait, scenario, target, fold)
    manifest = load_task_manifest(DEFAULT_TASK_MANIFEST)
    match = manifest.loc[manifest["split_task_id"].eq(name)]
    if len(match) != 1:
        raise ValueError(f"Explicit task {name} did not resolve to one manifest row")
    return task_from_manifest_record(match.iloc[0].to_dict(), DEFAULT_TASK_MANIFEST)


def task_identity(task: SplitTask) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "split_task_id": task.split_task_id,
        "trait": task.trait,
        "scenario": task.scenario,
        "target_environment": task.target_environment,
        "fold": task.fold,
        "split_dir": task.split_dir_relative,
        "output_key": task.output_key,
        "available": task.available,
        "low_sample_test": task.low_sample_test,
        "stability_flag": task.stability_flag,
    }


def unavailable_task_payload(task: SplitTask, model_name: str) -> dict[str, Any]:
    return {
        "status": "SKIP",
        "reason": "manifest available=false; formal test has fewer than 12 records",
        "model_name": model_name,
        **task_identity(task),
        "formal_training_performed": False,
    }


def _unique_strings(values: np.ndarray, label: str) -> np.ndarray:
    result = np.asarray(values).astype(str)
    if result.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional")
    if pd.Series(result).duplicated().any():
        raise ValueError(f"{label} contains duplicate IDs")
    return result


def load_dosage_npz(path: Path = DEFAULT_DOSAGE_NPZ) -> DosageMatrix:
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {"allele2_dosage", "material_ids", "marker_ids"}
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"Dosage NPZ lacks fields: {missing}")
        dosage = np.asarray(archive["allele2_dosage"], dtype=np.float32)
        materials = _unique_strings(archive["material_ids"], "dosage material_ids")
        markers = _unique_strings(archive["marker_ids"], "dosage marker_ids")
    if dosage.shape != (308, 16815):
        raise ValueError(f"Formal dosage shape must be [308,16815], got {dosage.shape}")
    if dosage.shape != (len(materials), len(markers)):
        raise ValueError("Dosage axes and ID lengths differ")
    finite = np.isfinite(dosage)
    if finite.any() and not np.isin(dosage[finite], [0.0, 1.0, 2.0]).all():
        bad = np.unique(dosage[finite][~np.isin(dosage[finite], [0.0, 1.0, 2.0])])
        raise ValueError(f"Dosage contains values outside 0/1/2: {bad[:10]}")
    summary = {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "shape": list(dosage.shape),
        "dtype": str(dosage.dtype),
        "finite_counts": {
            str(value): int(np.count_nonzero(dosage == value)) for value in range(3)
        },
        "missing_count": int(np.count_nonzero(~finite)),
        "direction": "fixed declared allele_2 count from snp_index; never train-flipped",
        "snp_removed": 0,
        "snp_order_preserved": True,
    }
    return DosageMatrix(
        dosage,
        materials,
        markers,
        {value: index for index, value in enumerate(materials.tolist())},
        summary,
    )


def load_category_npz(path: Path = DEFAULT_CATEGORY_NPZ) -> CategoryMatrix:
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {"category_id", "material_ids", "marker_ids"}
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"Category NPZ lacks fields: {missing}")
        category = np.asarray(archive["category_id"])
        materials = _unique_strings(archive["material_ids"], "category material_ids")
        markers = _unique_strings(archive["marker_ids"], "category marker_ids")
    if category.shape != (308, 16815) or category.dtype != np.uint8:
        raise ValueError(
            f"Formal category contract failed: {category.shape}/{category.dtype}"
        )
    if category.size and (int(category.min()) < 0 or int(category.max()) > 11):
        raise ValueError("Category IDs must be in [0,11]")
    if np.count_nonzero(category == PAD_ID):
        raise ValueError("Formal real SNP positions contain PAD=0")
    counts = np.bincount(category.ravel(), minlength=12)
    return CategoryMatrix(
        category,
        materials,
        markers,
        {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "shape": list(category.shape),
            "dtype": str(category.dtype),
            "category_counts": {str(i): int(counts[i]) for i in range(12)},
            "unknown_count": int(counts[UNKNOWN_ID]),
            "pad_count": int(counts[PAD_ID]),
            "representation": "exact unordered diploid A/C/G/T category IDs 1..10",
            "imputed": False,
            "standardized": False,
        },
    )


def verify_genotype_axes(
    dosage: DosageMatrix,
    category: CategoryMatrix | None,
    snp_index_csv: Path,
) -> dict[str, Any]:
    if category is not None:
        if not np.array_equal(dosage.material_ids, category.material_ids):
            raise ValueError("Dosage/category material order differs")
        if not np.array_equal(dosage.marker_ids, category.marker_ids):
            raise ValueError("Dosage/category SNP order differs")
        unknown = category.category_id == UNKNOWN_ID
        if not np.array_equal(np.isnan(dosage.dosage), unknown):
            raise ValueError("Dosage missing mask and nucleotide UNKNOWN mask differ")
    snp_index = pd.read_csv(snp_index_csv, low_memory=False)
    if "marker_id" not in snp_index:
        raise ValueError("SNP index lacks marker_id")
    index_ids = snp_index["marker_id"].astype(str).to_numpy()
    if not np.array_equal(index_ids, dosage.marker_ids):
        raise ValueError("Dosage/SNP-index order differs")
    return {
        "snp_index_path": str(Path(snp_index_csv).resolve()),
        "snp_index_sha256": sha256_file(Path(snp_index_csv)),
        "marker_count": len(index_ids),
        "dosage_snp_order_exact": True,
        "category_snp_order_exact": category is not None,
        "material_order_exact_between_encodings": category is not None,
        "snp_removed": 0,
    }


def _expected_csv_fold(task: SplitTask) -> str:
    return task.target_environment if task.scenario == "environment_holdout" else str(task.fold)


def _load_partition(path: Path, partition: str, task: SplitTask) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    missing = sorted(REQUIRED_SPLIT_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"{partition} split lacks columns: {missing}")
    if frame.empty:
        if task.available:
            raise ValueError(f"Available task has empty {partition} split")
        return frame.copy()
    frame = frame.copy()
    for column in (
        "sample_id",
        "material_id",
        "environment_id",
        "trait",
        "scenario",
        "partition",
        "task_id",
    ):
        frame[column] = frame[column].astype(str)
    frame["phenotype"] = pd.to_numeric(frame["phenotype"], errors="coerce")
    if not np.isfinite(frame["phenotype"].to_numpy(dtype=float)).all():
        raise ValueError(f"{partition} phenotype contains NaN/Inf")
    if frame["sample_id"].duplicated().any():
        raise ValueError(f"{partition} duplicates sample_id")
    expected = {
        "trait": {task.trait},
        "scenario": {task.scenario},
        "partition": {partition},
        "task_id": {task.split_task_id},
        "fold": {_expected_csv_fold(task)},
        "seed": {"3407"},
    }
    observed = {
        "trait": set(frame["trait"]),
        "scenario": {value.upper() for value in frame["scenario"]},
        "partition": set(frame["partition"]),
        "task_id": set(frame["task_id"]),
        "fold": set(frame["fold"].astype(str)),
        "seed": set(frame["seed"].astype(str)),
    }
    for column, values in expected.items():
        if observed[column] != values:
            raise ValueError(
                f"{partition} {column} mismatch: {observed[column]} != {values}"
            )
    return frame.reset_index(drop=True)


def scenario_leakage_audit(
    task: SplitTask, frames: Mapping[str, pd.DataFrame]
) -> dict[str, Any]:
    samples = {
        name: set(frame["sample_id"].astype(str)) for name, frame in frames.items()
    }
    materials = {
        name: set(frame["material_id"].astype(str)) for name, frame in frames.items()
    }
    environments = {
        name: set(frame["environment_id"].astype(str)) for name, frame in frames.items()
    }
    overlaps: dict[str, int] = {}
    for index, left in enumerate(PARTITIONS):
        for right in PARTITIONS[index + 1 :]:
            overlap = samples[left] & samples[right]
            overlaps[f"{left}__{right}"] = len(overlap)
            if overlap:
                raise ValueError(f"sample_id leakage between {left}/{right}")
    material_overlap = {
        "train__validation": len(materials["train"] & materials["validation"]),
        "train__test": len(materials["train"] & materials["test"]),
        "validation__test": len(materials["validation"] & materials["test"]),
    }
    if task.scenario == "M1":
        if any(material_overlap.values()):
            raise ValueError(f"M1 material leakage: {material_overlap}")
        if not environments["validation"].issubset(environments["train"]):
            raise ValueError("M1 validation has unseen environment")
        if not environments["test"].issubset(environments["train"]):
            raise ValueError("M1 test has unseen environment")
        rule = "unseen genotype groups; validation/test environments seen in train"
    elif task.scenario == "environment_holdout":
        target = task.target_environment
        if target in environments["train"] or target in environments["validation"]:
            raise ValueError("environment_holdout target environment leaked")
        if environments["test"] not in ({target}, set()):
            raise ValueError("environment_holdout test environment differs from target")
        if not materials["test"].issubset(materials["train"]):
            raise ValueError("environment_holdout test includes train-unseen materials")
        if materials["train"] & materials["validation"]:
            raise ValueError("environment_holdout validation materials overlap train")
        if materials["validation"] & materials["test"]:
            raise ValueError("environment_holdout validation materials overlap test")
        rule = "unseen target environment; formal test genotypes seen in train"
    elif task.scenario == "joint_holdout":
        target = task.target_environment
        if target in environments["train"] or target in environments["validation"]:
            raise ValueError("joint_holdout target environment leaked")
        if environments["test"] not in ({target}, set()):
            raise ValueError("joint_holdout test environment differs from target")
        if materials["test"] & (materials["train"] | materials["validation"]):
            raise ValueError("joint_holdout test materials leaked")
        if materials["train"] & materials["validation"]:
            raise ValueError("joint_holdout validation materials overlap train")
        rule = "unseen genotype group and unseen target environment"
    else:
        raise ValueError(f"Unknown scenario: {task.scenario}")
    return {
        "scenario": task.scenario,
        "rule": rule,
        "sample_id_partitions_disjoint": True,
        "pairwise_sample_overlap_counts": overlaps,
        "material_overlap_counts": material_overlap,
        "passed": True,
    }


def _count_frame(frame: pd.DataFrame) -> dict[str, int]:
    return {
        "records": int(len(frame)),
        "materials": int(frame["material_id"].nunique()),
        "environments": int(frame["environment_id"].nunique()),
    }


def load_split_frames(task: SplitTask) -> dict[str, pd.DataFrame]:
    summary_path = task.split_dir / "split_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing split summary: {summary_path}")
    summary = read_json(summary_path)
    frames = {
        partition: _load_partition(
            task.split_dir / f"{partition}.csv", partition, task
        )
        for partition in PARTITIONS
    }
    for key, expected in {
        "task_id": task.split_task_id,
        "trait": task.trait,
        "scenario": task.scenario,
    }.items():
        observed = summary.get(key)
        if key == "scenario" and observed is not None:
            observed = str(observed).upper()
        if observed != expected:
            raise ValueError(f"split_summary {key} mismatch: {observed}/{expected}")
    counts = {name: _count_frame(frame) for name, frame in frames.items()}
    for partition in PARTITIONS:
        for field_name, value in counts[partition].items():
            declared = int(summary.get(partition, {}).get(field_name, -1))
            if declared != value:
                raise ValueError(
                    f"split_summary {partition}.{field_name}: {declared}/{value}"
                )
            if task.manifest_record:
                manifest_value = int(
                    task.manifest_record[f"{partition}_{field_name}"]
                )
                if manifest_value != value:
                    raise ValueError(
                        f"manifest {partition}_{field_name}: {manifest_value}/{value}"
                    )
    actual_available = counts["test"]["records"] >= 12
    actual_low = task.scenario == "joint_holdout" and 12 <= counts["test"]["records"] <= 19
    actual_stability = (
        "unavailable"
        if not actual_available
        else "unstable_small_n"
        if actual_low
        else "standard"
    )
    if (
        task.available != actual_available
        or task.low_sample_test != actual_low
        or task.stability_flag != actual_stability
    ):
        raise ValueError(f"Manifest availability flags mismatch for {task.split_task_id}")
    file_hashes = summary.get("file_sha256", {})
    for partition in PARTITIONS:
        if file_hashes.get(partition) != sha256_file(
            task.split_dir / f"{partition}.csv"
        ):
            raise ValueError(f"Split SHA mismatch: {task.split_task_id}/{partition}")
    scenario_leakage_audit(task, frames)
    return frames


def _import_preprocessing_functions():
    for candidate in (PROJECT_ROOT, WHEAT_PREPARATION_DIR):
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    from .preprocessing_fip import (
        fit_environment_preprocessor,
        fit_genotype_preprocessor,
        transform_environment,
        transform_genotype,
    )

    return (
        fit_genotype_preprocessor,
        transform_genotype,
        fit_environment_preprocessor,
        transform_environment,
    )


def prepare_model_data(
    task: SplitTask,
    *,
    input_mode: str,
    dosage_npz: Path = DEFAULT_DOSAGE_NPZ,
    category_npz: Path = DEFAULT_CATEGORY_NPZ,
    snp_index_csv: Path = DEFAULT_SNP_INDEX,
    environment_csv: Path = DEFAULT_ENVIRONMENT_CSV,
    environment_schema_json: Path = DEFAULT_ENVIRONMENT_SCHEMA,
) -> PreparedModelData:
    if not task.available:
        raise UnavailableTaskError(
            f"Task {task.task_id}/{task.split_task_id} has available=false"
        )
    if input_mode not in {"dosage", "nucleotide"}:
        raise ValueError(f"Unknown input_mode: {input_mode}")
    required = [
        dosage_npz,
        snp_index_csv,
        environment_csv,
        environment_schema_json,
        task.split_dir / "split_summary.json",
        *(task.split_dir / f"{partition}.csv" for partition in PARTITIONS),
    ]
    if input_mode == "nucleotide":
        required.append(category_npz)
    missing = [str(path) for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Required real model inputs are missing: {missing}")
    frames = load_split_frames(task)
    dosage = load_dosage_npz(dosage_npz)
    category = load_category_npz(category_npz) if input_mode == "nucleotide" else None
    axis_audit = verify_genotype_axes(dosage, category, snp_index_csv)
    material_rows: dict[str, np.ndarray] = {}
    for partition, frame in frames.items():
        absent = sorted(set(frame["material_id"].astype(str)) - set(dosage.material_to_row))
        if absent:
            raise ValueError(f"{partition} materials lack public SNP rows: {absent[:10]}")
        material_rows[partition] = np.asarray(
            [dosage.material_to_row[value] for value in frame["material_id"].astype(str)],
            dtype=np.int64,
        )
    train_material_ids = (
        frames["train"]["material_id"].astype(str).drop_duplicates().tolist()
    )
    train_rows = np.asarray(
        [dosage.material_to_row[value] for value in train_material_ids], dtype=np.int64
    )
    (
        fit_genotype_preprocessor,
        transform_genotype,
        fit_environment_preprocessor,
        transform_environment,
    ) = _import_preprocessing_functions()
    genotype_fit = fit_genotype_preprocessor(dosage.dosage, train_rows)
    standardized_dosage = transform_genotype(dosage.dosage, genotype_fit)
    if not np.isfinite(standardized_dosage).all():
        raise RuntimeError("Train-only dosage transform produced NaN/Inf")

    environment_frame = pd.read_csv(environment_csv, low_memory=False)
    schema = read_json(environment_schema_json)
    candidate_features = list(schema.get("numeric_feature_columns", []))
    train_environment_ids = list(
        dict.fromkeys(frames["train"]["environment_id"].astype(str).tolist())
    )
    environment_fit = fit_environment_preprocessor(
        environment_frame, candidate_features, train_environment_ids
    )
    environment_all, environment_ids = transform_environment(
        environment_frame, environment_fit
    )
    environment_lookup = {
        value: environment_all[index] for index, value in enumerate(environment_ids)
    }
    environment_x: dict[str, np.ndarray] = {}
    for partition, frame in frames.items():
        absent = sorted(set(frame["environment_id"].astype(str)) - set(environment_lookup))
        if absent:
            raise ValueError(f"{partition} environments lack feature vectors: {absent}")
        environment_x[partition] = np.stack(
            [environment_lookup[value] for value in frame["environment_id"].astype(str)]
        ).astype(np.float32)
        if not np.isfinite(environment_x[partition]).all():
            raise ValueError(f"{partition} environment matrix contains NaN/Inf")
    phenotype = {
        name: frame["phenotype"].to_numpy(dtype=np.float32)
        for name, frame in frames.items()
    }
    phenotype_mean = float(phenotype["train"].mean())
    phenotype_std = float(phenotype["train"].std(ddof=0))
    if not math.isfinite(phenotype_std) or phenotype_std <= 0:
        raise ValueError("Training phenotype standard deviation is invalid")
    phenotype_standardized = {
        name: ((values - phenotype_mean) / phenotype_std).astype(np.float32)
        for name, values in phenotype.items()
    }
    all_environments = sorted(
        set().union(
            *[set(frame["environment_id"].astype(str)) for frame in frames.values()]
        )
    )
    environment_group_map = {
        environment: index for index, environment in enumerate(all_environments)
    }
    environment_group_ids = {
        name: frame["environment_id"]
        .astype(str)
        .map(environment_group_map)
        .to_numpy(dtype=np.int64)
        for name, frame in frames.items()
    }
    train_sample_ids = frames["train"]["sample_id"].astype(str).tolist()
    preprocessing_summary = {
        "task": task_identity(task),
        "input_mode": input_mode,
        "input_contract": (
            "exact diploid nucleotide category plus fixed-direction dosage backbone"
            if input_mode == "nucleotide"
            else "fixed-direction 0/1/2 declared-allele_2 dosage only"
        ),
        "dosage": dosage.summary,
        "category": category.summary if category is not None else None,
        "genotype_axis_audit": axis_audit,
        "record_counts": {name: int(len(frame)) for name, frame in frames.items()},
        "scenario_leakage": scenario_leakage_audit(task, frames),
        "dosage_preprocessor": {
            "fit_partition": "train",
            "fit_scope": "unique train material genotype rows only",
            "fit_material_ids": train_material_ids,
            "fit_material_ids_sha256": sequence_sha256(train_material_ids),
            "validation_used": False,
            "test_used": False,
            "fixed_allele_direction_not_flipped": True,
            "all_missing_snp_count": len(genotype_fit["all_missing_snp_indices"]),
            "zero_variance_snp_count": len(genotype_fit["zero_variance_snp_indices"]),
        },
        "environment_preprocessor": {
            "fit_partition": "train",
            "fit_scope": environment_fit["fit_scope"],
            "train_environment_ids": list(environment_fit["train_environment_ids"]),
            "retained_features": list(environment_fit["retained_features"]),
            "validation_used": False,
            "test_used": False,
        },
        "phenotype_standardization": {
            "fit_partition": "train",
            "fit_scope": "train records only",
            "train_sample_count": len(train_sample_ids),
            "train_sample_ids_sha256": sequence_sha256(train_sample_ids),
            "mean": phenotype_mean,
            "std_ddof_0": phenotype_std,
            "validation_used": False,
            "test_used": False,
            "phenotype_imputation": False,
        },
        "validation_used_for_preprocessing": False,
        "test_used_for_preprocessing": False,
        "snp_order_preserved": True,
        "snp_removed": 0,
    }
    return PreparedModelData(
        task=task,
        frames=frames,
        dosage=dosage,
        dosage_standardized=standardized_dosage,
        dosage_mean=np.asarray(genotype_fit["means"], dtype=np.float32),
        dosage_std=np.asarray(genotype_fit["scales"], dtype=np.float32),
        category=category,
        material_rows=material_rows,
        environment_x=environment_x,
        environment_group_ids=environment_group_ids,
        phenotype=phenotype,
        phenotype_standardized=phenotype_standardized,
        phenotype_mean=phenotype_mean,
        phenotype_std=phenotype_std,
        preprocessing_summary=preprocessing_summary,
        input_mode=input_mode,
    )


def regression_metrics(
    y_true: Sequence[float], y_pred: Sequence[float]
) -> dict[str, Any]:
    true, pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if true.shape != pred.shape:
        raise ValueError(f"Metric shape mismatch: {true.shape}/{pred.shape}")
    valid = np.isfinite(true) & np.isfinite(pred)
    n_input = int(true.size)
    true, pred = true[valid], pred[valid]
    result: dict[str, Any] = {
        "n_records": int(len(true)),
        "n_input_records": n_input,
        "n_nonfinite_dropped": int(n_input - len(true)),
    }
    if not len(true):
        return {
            **result,
            "pearson": math.nan,
            "pearson_reason": "no_finite_record_pairs",
            "spearman": math.nan,
            "spearman_reason": "no_finite_record_pairs",
            "rmse": math.nan,
            "mae": math.nan,
            "r2": math.nan,
            "r2_reason": "no_finite_record_pairs",
        }
    error = pred - true
    if len(true) < 2 or true.std() <= 0 or pred.std() <= 0:
        pearson = math.nan
        pearson_reason = (
            "fewer_than_two_records"
            if len(true) < 2
            else "observed_is_constant"
            if true.std() <= 0
            else "prediction_is_constant"
        )
    else:
        pearson = float(np.corrcoef(true, pred)[0, 1])
        pearson_reason = None
    true_rank = pd.Series(true).rank(method="average").to_numpy()
    pred_rank = pd.Series(pred).rank(method="average").to_numpy()
    if len(true) < 2 or true_rank.std() <= 0 or pred_rank.std() <= 0:
        spearman = math.nan
        spearman_reason = "insufficient_or_constant_rank"
    else:
        spearman = float(np.corrcoef(true_rank, pred_rank)[0, 1])
        spearman_reason = None
    sst = float(np.square(true - true.mean()).sum())
    return {
        **result,
        "pearson": pearson,
        "pearson_reason": pearson_reason,
        "spearman": spearman,
        "spearman_reason": spearman_reason,
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(np.mean(np.abs(error))),
        "r2": 1.0 - float(np.square(error).sum()) / sst if sst > 0 else math.nan,
        "r2_reason": None if sst > 0 else "observed_is_constant",
    }


def group_metrics_by_environment(
    frame: pd.DataFrame, predictions: Sequence[float]
) -> pd.DataFrame:
    work = frame[["environment_id", "phenotype"]].copy()
    if len(work) != len(predictions):
        raise ValueError("Frame/prediction length mismatch")
    work["predicted"] = np.asarray(predictions, dtype=float)
    return pd.DataFrame(
        [
            {
                "environment_id": environment,
                **regression_metrics(group["phenotype"], group["predicted"]),
            }
            for environment, group in work.groupby("environment_id", sort=True)
        ]
    )


def prediction_frame(
    frame: pd.DataFrame,
    predictions: Sequence[float],
    partition: str,
    *,
    task: SplitTask,
    model_name: str,
) -> pd.DataFrame:
    if len(frame) != len(predictions):
        raise ValueError("Frame/prediction length mismatch")
    result = pd.DataFrame(
        {
            "model_name": model_name,
            "task_id": task.task_id,
            "split_task_id": task.split_task_id,
            "trait": task.trait,
            "scenario": task.scenario,
            "target_environment": task.target_environment,
            "fold": task.fold,
            "split_dir": task.split_dir_relative,
            "sample_id": frame["sample_id"].astype(str).to_numpy(),
            "material_id": frame["material_id"].astype(str).to_numpy(),
            "environment_id": frame["environment_id"].astype(str).to_numpy(),
            "observed": frame["phenotype"].to_numpy(dtype=float),
            "predicted": np.asarray(predictions, dtype=float),
            "partition": partition,
        }
    )
    return result[PREDICTION_COLUMNS]


def compact_validation_summary(data: PreparedModelData) -> dict[str, Any]:
    return {
        "data_source": data.data_source,
        "real_data_validation_completed": True,
        **task_identity(data.task),
        "input_mode": data.input_mode,
        "input_contract": data.preprocessing_summary["input_contract"],
        "material_count": len(data.dosage.material_ids),
        "snp_count": len(data.dosage.marker_ids),
        "record_counts": {
            key: int(len(value)) for key, value in data.frames.items()
        },
        "environment_dimension": int(data.environment_x["train"].shape[1]),
        "snp_order_preserved": True,
        "snp_removed": 0,
        "scenario_aware_leakage_check": data.preprocessing_summary[
            "scenario_leakage"
        ]["passed"],
        "dosage_fit_source": data.preprocessing_summary["dosage_preprocessor"],
        "environment_fit_source": data.preprocessing_summary[
            "environment_preprocessor"
        ],
        "phenotype_fit_source": data.preprocessing_summary[
            "phenotype_standardization"
        ],
        "validation_used_for_preprocessing": False,
        "test_used_for_preprocessing": False,
    }


def formal_output_base(model_slug: str, task: SplitTask) -> Path:
    return OUTPUTS_ROOT / "formal" / model_slug / Path(task.output_key)


def default_formal_output_dir(model_slug: str, task: SplitTask, seed: int) -> Path:
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    array_id = os.environ.get("SLURM_ARRAY_TASK_ID")
    if job_id:
        suffix = f"job{job_id}" + (f"_{array_id}" if array_id is not None else "")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix = f"joblocal_{stamp}_{os.getpid()}"
    return formal_output_base(model_slug, task) / f"seed{seed}_{suffix}"


def ensure_new_output(path: Path) -> None:
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def write_slurm_identity(output_dir: Path) -> None:
    for name in ("SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"):
        value = os.environ.get(name)
        if value is not None:
            (Path(output_dir) / name).write_text(value + "\n", encoding="utf-8")


def metrics_payload(
    *,
    model_name: str,
    task: SplitTask,
    seed: int,
    validation_metrics: Mapping[str, Any],
    test_metrics: Mapping[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "model_name": model_name,
        **task_identity(task),
        "seed": int(seed),
        "validation_metrics": dict(validation_metrics),
        "test_metrics": dict(test_metrics),
        "test_used_for_model_selection": False,
        **extra,
    }


__all__ = [name for name in globals() if not name.startswith("_")]

def required_realpaths(**paths):
    """Resolve required input file paths and fail early if any are missing.

    Compatibility helper used by train_exgep_nucleotide.py.
    """
    resolved = {}
    missing = {}
    for name, value in paths.items():
        if value is None:
            missing[name] = None
            continue
        path = Path(value).expanduser().resolve()
        if not path.exists():
            missing[name] = str(path)
        resolved[name] = path
    if missing:
        details = ", ".join(f"{k}={v}" for k, v in missing.items())
        raise FileNotFoundError(f"Missing required input paths: {details}")
    return resolved
