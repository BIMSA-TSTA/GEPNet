#!/usr/bin/env python3
"""Shared, read-only helpers for the FIP1 wheat preparation workflow."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


SEED = 3407
DATASET_DIRNAME = "FIP1_308_final_dataset_direct_GABI"
GENOTYPE_CSV = "FIP1_308_SNP_diplotype_from_GABI90K.csv"
GENOTYPE_NPZ = "FIP1_308_SNP_diplotype_from_GABI90K.npz"
MARKER_CSV = "FIP1_308_SNP_marker_info_from_GABI90K.csv"
PHENOTYPE_PKL = "FIP1_308_phenotype_plot_level.pkl"
ENVIRONMENT_PKL = "FIP1_308_environment_by_yearsite.pkl"
REPORT_CSV = "FIP1_308_direct_GABI_final_dataset_report.csv"

MISSING_TOKENS = {
    "",
    "NA",
    "NAN",
    "NULL",
    "NONE",
    "N",
    "NN",
    "--",
    "-",
    ".",
    "?",
    "NC",
}

TRAIT_SPECS = {
    "yield": {
        "column": "yield_adjusted_value",
        "label": "Adjusted grain yield",
        "unit": "t ha^-1",
        "status": "ready",
    },
    "height": {
        "column": "height_final_value",
        "label": "Final plant height",
        "unit": "m",
        "status": "ready",
    },
    "protein": {
        "column": "protein_value",
        "label": "Grain protein content",
        "unit": "%",
        "status": "ready",
    },
    "spike_count_final": {
        "column": "spike_count_values",
        "date_column": "spike_count_dates",
        "label": "Visible spike count at the last valid observation date",
        "unit": "count",
        "status": "ready_derived_last_valid_dated_observation",
    },
}

# Retained explicitly for provenance, but excluded from the formal four-trait
# comparison because its numerical unit has not been independently confirmed.
EXCLUDED_TRAIT_SPECS = {
    "heading_gdd": {
        "column": "heading_value",
        "date_column": "heading_date",
        "reason": "numeric unit not independently confirmed",
    }
}


@dataclass(frozen=True)
class SourcePaths:
    fip_root: Path
    data_dir: Path
    genotype_csv: Path
    genotype_npz: Path
    marker_csv: Path
    phenotype_pkl: Path
    environment_pkl: Path
    report_csv: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def default_fip_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_sources(
    fip_root: Path | str | None = None,
    data_dir: Path | str | None = None,
) -> SourcePaths:
    root = Path(fip_root).resolve() if fip_root else default_fip_root()
    dataset = Path(data_dir).resolve() if data_dir else root / DATASET_DIRNAME
    return SourcePaths(
        fip_root=root,
        data_dir=dataset,
        genotype_csv=dataset / GENOTYPE_CSV,
        genotype_npz=dataset / GENOTYPE_NPZ,
        marker_csv=dataset / MARKER_CSV,
        phenotype_pkl=dataset / PHENOTYPE_PKL,
        environment_pkl=dataset / ENVIRONMENT_PKL,
        report_csv=dataset / REPORT_CSV,
    )


def default_output_dir() -> Path:
    return Path(__file__).resolve().parent


def configure_logging(verbose: bool = False) -> logging.Logger:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )
    return logging.getLogger("wheat_v15_preparation")


def require_files(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required files are missing:\n" + "\n".join(missing))


def ensure_output_dir(path: Path | str) -> Path:
    output = Path(path).resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    raise TypeError(f"Cannot JSON-encode {type(value)!r}")


def save_run_config(
    output_dir: Path,
    script_name: str,
    arguments: dict[str, Any],
    sources: SourcePaths | None = None,
) -> Path:
    config_dir = output_dir / "run_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "script": script_name,
        "processed_at": utc_now(),
        "arguments": arguments,
        "seed": SEED,
    }
    if sources is not None:
        payload["sources"] = asdict(sources)
    path = config_dir / f"{Path(script_name).stem}.json"
    write_json(path, payload)
    return path


def load_pickle_dataframe(path: Path) -> pd.DataFrame:
    """Load a trusted local pandas pickle and enforce a DataFrame result."""
    frame = pd.read_pickle(path)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{path} contains {type(frame).__name__}, not DataFrame")
    return frame


def normalize_exact_identifier(value: Any) -> tuple[str, str]:
    original = "" if pd.isna(value) else str(value)
    normalized = original.strip()
    rule = "identity" if normalized == original else "strip_surrounding_whitespace"
    return normalized, rule


def stable_sample_id(trait: str, material_id: str, environment_id: str) -> str:
    token = f"{trait}|{material_id}|{environment_id}".encode("utf-8")
    return hashlib.sha256(token).hexdigest()[:24]


def chromosome_sort_key(chromosome: str) -> tuple[int, str, int]:
    text = str(chromosome)
    if text.startswith("chr") and len(text) >= 5:
        number = text[3:-1]
        genome = text[-1]
        if number.isdigit() and genome in {"A", "B", "D"}:
            return int(number), genome, 0
    if text == "chrUn":
        return 98, text, 0
    return 99, text, 0


def numeric_feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"environment_id", "yearsite_uid", "harvest_year"}
    return [
        column
        for column in frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
    ]


def fit_train_only_dosage_transform(
    allele2_dosage: np.ndarray,
    train_rows: np.ndarray,
) -> dict[str, np.ndarray]:
    """Orient allele counts to training-set minor-allele dosage and fit imputation."""
    if allele2_dosage.ndim != 2:
        raise ValueError("allele2_dosage must be a 2D material x SNP matrix")
    if train_rows.size == 0:
        raise ValueError("At least one training material is required")
    train = allele2_dosage[train_rows].astype(np.float32, copy=True)
    train[train < 0] = np.nan
    allele2_frequency = np.nanmean(train / 2.0, axis=0)
    flip = np.nan_to_num(allele2_frequency, nan=0.0) > 0.5
    oriented_train = np.where(flip[None, :], 2.0 - train, train)
    mean = np.nanmean(oriented_train, axis=0)
    mean = np.nan_to_num(mean, nan=0.0).astype(np.float32)
    std = np.nanstd(oriented_train, axis=0)
    std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    return {
        "flip": flip.astype(bool),
        "impute_mean": mean,
        "standardize_mean": mean.copy(),
        "standardize_std": std,
        "allele2_frequency_train": np.nan_to_num(
            allele2_frequency, nan=np.nan
        ).astype(np.float32),
    }


def apply_dosage_transform(
    allele2_dosage: np.ndarray,
    transform: dict[str, np.ndarray],
    standardize: bool = False,
) -> np.ndarray:
    values = allele2_dosage.astype(np.float32, copy=True)
    values[values < 0] = np.nan
    values = np.where(transform["flip"][None, :], 2.0 - values, values)
    missing = ~np.isfinite(values)
    if missing.any():
        values[missing] = np.broadcast_to(
            transform["impute_mean"], values.shape
        )[missing]
    if standardize:
        values = (
            values - transform["standardize_mean"][None, :]
        ) / transform["standardize_std"][None, :]
    return values.astype(np.float32, copy=False)


def fit_train_only_environment_transform(
    environment_frame: pd.DataFrame,
    train_environment_ids: set[str],
) -> dict[str, Any]:
    if not train_environment_ids:
        raise ValueError("No training environments supplied")
    feature_columns = numeric_feature_columns(environment_frame)
    train = environment_frame[
        environment_frame["environment_id"].astype(str).isin(train_environment_ids)
    ][feature_columns].astype(float)
    if train.empty:
        raise ValueError("Training environment IDs do not match the feature table")
    median = train.median(axis=0, skipna=True).fillna(0.0)
    imputed = train.fillna(median)
    mean = imputed.mean(axis=0)
    std = imputed.std(axis=0, ddof=0).replace(0.0, 1.0).fillna(1.0)
    return {
        "feature_columns": feature_columns,
        "median": median.to_numpy(np.float32),
        "mean": mean.to_numpy(np.float32),
        "std": std.to_numpy(np.float32),
    }


def apply_environment_transform(
    environment_frame: pd.DataFrame,
    transform: dict[str, Any],
) -> np.ndarray:
    values = environment_frame[transform["feature_columns"]].to_numpy(
        dtype=np.float32, copy=True
    )
    missing = ~np.isfinite(values)
    if missing.any():
        values[missing] = np.broadcast_to(
            transform["median"], values.shape
        )[missing]
    values = (values - transform["mean"][None, :]) / transform["std"][None, :]
    return values.astype(np.float32, copy=False)
