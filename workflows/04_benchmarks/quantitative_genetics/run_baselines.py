#!/usr/bin/env python3
"""Run leakage-safe Reviewer 1 Comment 11 baselines on frozen ENV/G_AND_E tasks.

The task rows and train/validation/test records are read from the same frozen
FIP and G2F manifests used by the Reviewer 1 Comment 10 ablation.  The
baseline fits use the training rows only.  Validation rows select a fixed
ridge parameter for GBLUP and the reaction-norm kernel model.  Test rows are
used only for final Macro-PCC scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.sparse.linalg import LinearOperator, cg
except ImportError:  # pragma: no cover - reported clearly when a run starts
    LinearOperator = None
    cg = None

ENV_METHODS = ("genotype_mean", "GBLUP", "reaction_norm")
G_AND_E_METHODS = ("GBLUP", "reaction_norm")
LAMBDA_GRID = (0.01, 0.1, 1.0, 10.0)
TRAIT_COLUMNS = {
    "GY": ("Yield_Mg_ha", "yield", "Yield", "target"),
    "PH": ("Plant_Height_cm", "Plant height\n(cm)", "Plant height", "PH", "target"),
    "FT": ("Pollen_DAP_days", "Pollen DAP\n(days)", "Pollen DAP", "FT", "target"),
    "GTW": ("Twt_kg_\x6d3", "Twt\n(kg/g_and_e)", "Test weight", "GTW", "target"),
    "GM": ("Grain_Moisture", "Grain moisture\n(%)", "Grain moisture", "GM", "target"),
}

TRAIT_ALIASES = {
    "GY": ("yield", "yieldmgha", "grainyield", "grainyieldmgha"),
    "PH": ("plantheight", "plantheightcm", "height"),
    "FT": ("pollendap", "pollendapdays", "floweringtime", "flowering"),
    "GTW": ("twt", "twtkg\x6d3", "testweight", "grainweight", "thousandgrainweight"),
    "GM": ("grainmoisture", "grainmoisturepct", "moisture"),
}

TRAIT_MASTER_SUBDIR = {
    "GY": "grain_yield",
    "PH": "plant_height",
    "FT": "flowering_time",
    "GTW": "grain_test_weight",
    "GM": "grain_moisture",
}

# Physiological acceptance windows for the five G2F traits.  These are review-time
# guards, not transformations: a column is only accepted as trait T when its median
# and its bulk range are compatible with T.  The windows are wide enough for all
# released G2F years and narrow enough that a yield column cannot be mistaken for
# plant height, flowering time or test weight.
TRAIT_SPECS = {
    "GY": {"column": "Yield_Mg_ha", "unit": "Mg/ha", "bounds": (0.0, 30.0), "median": (3.0, 16.5)},
    "PH": {"column": "Plant_Height_cm", "unit": "cm", "bounds": (40.0, 500.0), "median": (100.0, 350.0)},
    "FT": {"column": "Pollen_DAP_days", "unit": "days after planting", "bounds": (25.0, 150.0), "median": (40.0, 100.0)},
    "GTW": {"column": "Twt_kg_\x6d3", "unit": "kg/g_and_e", "bounds": (100.0, 4000.0), "median": (400.0, 1000.0)},
    "GM": {"column": "Grain_Moisture", "unit": "%", "bounds": (1.0, 60.0), "median": (6.0, 40.0)},
}
MINIMUM_PHENOTYPE_FINITE_FRACTION = 0.90
MAXIMUM_OUT_OF_BOUNDS_FRACTION = 0.01
IDENTITY_COLUMNS = {
    "Hybrid",
    "Env",
    "Year",
    "Location",
    "source_row_id",
    "source_row_index",
    "material_id",
    "environment_id",
}
ENVIRONMENT_COLUMN_PREFIXES = (
    "weather_",
    "soil_",
    "env_",
    "temperature_",
    "humidity_",
    "precipitation_",
    "irradiance_",
)


class TraitResolutionError(ValueError):
    """Raised when no column in a G2F task master can be justified as the trait."""


def trait_spec(trait):
    key = str(trait).strip().upper()
    if key not in TRAIT_SPECS:
        raise TraitResolutionError(f"Unsupported G2F trait {trait!r}; known traits={sorted(TRAIT_SPECS)}")
    return TRAIT_SPECS[key]


def numeric_values(values):
    return pd.to_numeric(pd.Series(np.asarray(values).reshape(-1)), errors="coerce").to_numpy(dtype=float)


def column_statistics(values):
    finite = numeric_values(values)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {
            "n_records": int(np.asarray(values).size),
            "n_finite": 0,
            "finite_fraction": 0.0,
            "min": None,
            "q05": None,
            "median": None,
            "q95": None,
            "max": None,
            "n_unique": 0,
        }
    return {
        "n_records": int(np.asarray(values).size),
        "n_finite": int(finite.size),
        "finite_fraction": float(finite.size / max(np.asarray(values).size, 1)),
        "min": float(np.min(finite)),
        "q05": float(np.quantile(finite, 0.05)),
        "median": float(np.median(finite)),
        "q95": float(np.quantile(finite, 0.95)),
        "max": float(np.max(finite)),
        "n_unique": int(np.unique(finite).size),
    }


def trait_compatibility(trait, values, statistics=None):
    """Return (compatible, explanation) for a candidate phenotype column."""
    spec = trait_spec(trait)
    stats = statistics or column_statistics(values)
    observed = (
        f"n={stats['n_records']} median={stats['median']} range={stats['min']}..{stats['max']} "
        f"unit={spec['unit']}"
    )
    if stats["n_finite"] < 3 or stats["n_unique"] < 2:
        return False, f"too few distinct finite values; observed {observed}"
    if stats["finite_fraction"] < MINIMUM_PHENOTYPE_FINITE_FRACTION:
        return False, f"finite fraction {stats['finite_fraction']:.3f} below {MINIMUM_PHENOTYPE_FINITE_FRACTION}; observed {observed}"
    low, high = spec["median"]
    if not (low <= float(stats["median"]) <= high):
        return False, f"median outside the {trait} band {low}-{high}; observed {observed}"
    finite = numeric_values(values)
    finite = finite[np.isfinite(finite)]
    below, above = spec["bounds"]
    outside = float(np.mean((finite < below) | (finite > above)))
    if outside > MAXIMUM_OUT_OF_BOUNDS_FRACTION:
        return False, f"{outside:.3f} of values outside the {trait} bounds {below}-{above}; observed {observed}"
    return True, f"median in {low}-{high} and >=99% of values inside {below}-{above} {spec['unit']}"


def phenotype_slot_columns(frame):
    """Numeric, non-identity, non-environment columns: the only places a phenotype can live."""
    identity = {name.lower() for name in IDENTITY_COLUMNS}
    slots = []
    for column in frame.columns:
        name = str(column)
        if name.lower() in identity:
            continue
        if name.lower().startswith(ENVIRONMENT_COLUMN_PREFIXES):
            continue
        values = numeric_values(frame[column])
        if np.isfinite(values).sum() == 0:
            continue
        slots.append(name)
    return slots


def values_match_reference(values, reference, minimum_fraction=0.999, tolerance=1e-6):
    left = numeric_values(values)
    right = np.asarray(reference, dtype=float).reshape(-1)
    if left.size != right.size:
        return False
    keep = np.isfinite(left) & np.isfinite(right)
    if int(keep.sum()) < 3:
        return False
    return float(np.mean(np.isclose(left[keep], right[keep], rtol=0.0, atol=tolerance))) >= minimum_fraction


def load_g2f_yield_reference(frame, master_path):
    """Return the sibling GY.csv yield column aligned to ``frame`` rows, when available."""
    if master_path is None:
        return None
    master_path = Path(master_path)
    if master_path.suffix.lower() != ".csv":
        return None
    reference_path = master_path.with_name("GY.csv")
    try:
        if not reference_path.is_file() or reference_path.resolve() == master_path.resolve():
            return None
        header = pd.read_csv(reference_path, nrows=0, low_memory=False)
        column = find_trait_column(header.columns, "GY")
        if column is None:
            return None
        if "source_row_id" in frame.columns and "source_row_id" in header.columns:
            reference = pd.read_csv(reference_path, usecols=["source_row_id", column], low_memory=False)
            left_keys = frame["source_row_id"].astype(str).str.strip().str.split("::").str[-1]
            right_keys = reference["source_row_id"].astype(str).str.strip().str.split("::").str[-1]
            mapping = dict(zip(right_keys, reference[column].to_numpy(dtype=float)))
            return np.array([mapping.get(key, np.nan) for key in left_keys], dtype=float)
        reference = pd.read_csv(reference_path, usecols=[column], low_memory=False)
        if len(reference) != len(frame):
            return None
        return reference[column].to_numpy(dtype=float)
    except Exception as exc:  # pragma: no cover - defensive, reported as no reference
        print(f"[G2F] could not build yield reference from {reference_path}: {exc!r}", flush=True)
        return None


def resolve_phenotype_source(frame, trait, master_path=None, yield_reference=None, hints=()):
    """Identify the phenotype column for ``trait`` and explain why it is accepted.

    G2F task masters derived from the paper109 master can store the requested trait in
    a column that is still labelled ``Yield_Mg_ha``.  The resolver accepts such a column
    only when the values are physiologically compatible with the declared trait, the
    master file name identifies the same trait, and (when a sibling GY.csv exists) the
    values are demonstrably not a copy of grain yield.
    """
    trait = str(trait).strip().upper()
    spec = trait_spec(trait)
    canonical = spec["column"]
    master_name = Path(master_path).name if master_path is not None else ""
    stem = Path(master_path).stem.upper() if master_path is not None else ""

    def result(column, reason, detail, statistics):
        return {
            "column": str(column),
            "canonical": canonical,
            "renamed_from": "" if str(column) == canonical else str(column),
            "reason": reason,
            "detail": detail,
            "statistics": statistics,
            "master_name": master_name,
            "yield_reference_checked": yield_reference is not None,
        }

    for hint in hints:
        hint = str(hint or "")
        if hint and hint in frame.columns:
            statistics = column_statistics(frame[hint])
            compatible, detail = trait_compatibility(trait, frame[hint], statistics)
            if compatible:
                return result(hint, "task_manifest_hint", detail, statistics)

    labeled = find_trait_column(frame.columns, trait)
    if labeled is not None:
        statistics = column_statistics(frame[labeled])
        compatible, detail = trait_compatibility(trait, frame[labeled], statistics)
        if compatible:
            return result(labeled, "named_column", detail, statistics)
        named_failure = f"column {labeled!r} failed the {trait} check ({detail})"
    else:
        named_failure = f"no column name matched the {trait} aliases"

    slots = phenotype_slot_columns(frame)
    evaluated = []
    for name in slots:
        statistics = column_statistics(frame[name])
        compatible, detail = trait_compatibility(trait, frame[name], statistics)
        evaluated.append((name, compatible, detail, statistics))
    passing = [item for item in evaluated if item[1]]

    def diagnostic():
        lines = [f"trait={trait} master={master_name or '<in-memory>'} {named_failure}"]
        for name, compatible, detail, statistics in evaluated:
            lines.append(
                f"  candidate {name!r}: {'compatible' if compatible else 'incompatible'} - {detail} "
                f"(min={statistics['min']} q05={statistics['q05']} median={statistics['median']} "
                f"q95={statistics['q95']} max={statistics['max']})"
            )
        if not evaluated:
            lines.append("  no numeric non-environment column is available")
        return "\n".join(lines)

    if not passing:
        raise TraitResolutionError("No column can be justified as the requested G2F trait.\n" + diagnostic())
    if len(passing) > 1:
        raise TraitResolutionError(
            "More than one column is compatible with the requested G2F trait, refusing to guess.\n" + diagnostic()
        )

    name, _, detail, statistics = passing[0]
    duplicates_yield = (
        trait != "GY"
        and yield_reference is not None
        and values_match_reference(frame[name], yield_reference)
    )
    if duplicates_yield:
        raise TraitResolutionError(
            f"Column {name!r} of {master_name or '<in-memory>'} is an exact copy of the GY.csv yield column, "
            f"so it cannot be used as {trait}.\n" + diagnostic()
        )
    if trait != "GY" and stem != trait and yield_reference is None:
        if trait == "GM":
            raise TraitResolutionError(
                f"Column {name!r} of {master_name or '<in-memory>'} is numeric and compatible with {trait}, but the "
                "file name does not identify the trait and no GY.csv reference is available to exclude a mislabelled "
                "yield column. Rename the master to GM.csv or pass --g2f-master-csv.\n" + diagnostic()
            )
        return result(name, "unique_compatible_slot", detail, statistics)
    reason = "renamed_slot_by_file_name" if stem == trait else "renamed_slot_verified_against_gy"
    return result(name, reason, detail, statistics)


def normalized_column_name(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def normalized_join_values(frame, keys):
    out = frame[keys].copy()
    for key in keys:
        values = out[key].astype(str).str.strip()
        if key in {"source_row_id", "source_row_index"}:
            values = values.str.split("::").str[-1]
            numeric = pd.to_numeric(values, errors="coerce")
            if numeric.notna().any():
                values = numeric.round().astype("Int64").astype(str)
        elif key == "Year":
            numeric = pd.to_numeric(values, errors="coerce")
            values = numeric.round().astype("Int64").astype(str)
        elif key == "Env":
            values = values.str.lower().str.replace(r"_\d{4}$", "", regex=True)
        elif key in {"Hybrid", "Location"}:
            values = values.str.lower()
        out[key] = values
    return out


def standardize_identity_columns(frame):
    out = frame.copy()
    lower_to_actual = {str(column).lower(): column for column in out.columns}
    aliases = {
        "source_row_id": ("source_row_id", "phenotype_source_row_id"),
        "source_row_index": ("source_row_index", "row_index", "original_row_index"),
        "Env": ("env", "environment", "environment_id"),
        "Year": ("year", "harvest_year"),
        "Hybrid": ("hybrid", "material_id", "material"),
        "Location": ("location", "loc"),
    }
    rename = {}
    for canonical, names in aliases.items():
        if canonical in out.columns:
            continue
        for name in names:
            actual = lower_to_actual.get(name.lower())
            if actual is not None:
                rename[actual] = canonical
                break
    return out.rename(columns=rename)


def find_trait_column(columns, trait):
    columns = list(columns)
    direct = {str(column): column for column in columns}
    for candidate in TRAIT_COLUMNS.get(str(trait), ()):
        if candidate in direct:
            return direct[candidate]
    normalized = {}
    for column in columns:
        normalized.setdefault(normalized_column_name(column), column)
    for alias in TRAIT_ALIASES.get(str(trait), ()):
        if alias in normalized:
            return normalized[alias]
    return None


def finite_pcc(y, prediction, minimum=3):
    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    keep = np.isfinite(y) & np.isfinite(prediction)
    y = y[keep]
    prediction = prediction[keep]
    if len(y) < minimum or np.std(y) <= 0 or np.std(prediction) <= 0:
        return float("nan")
    return float(np.corrcoef(y, prediction)[0, 1])


def metrics(frame, environment, target, prediction):
    values = []
    total_groups = 0
    for _, group in frame.groupby(environment, sort=True):
        total_groups += 1
        value = finite_pcc(group[target], group[prediction])
        if math.isfinite(value):
            values.append(value)
    pooled = finite_pcc(frame[target], frame[prediction], minimum=2)
    return {
        "macro_pcc": float(np.mean(values)) if values else float("nan"),
        "pooled_pcc": pooled,
        "n_test_environments": int(len(values)),
        "n_test_environments_total": int(total_groups),
        "test_records": int(len(frame)),
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(value, *roots):
    path = Path(str(value)).expanduser()
    if path.is_file():
        return path.resolve()
    for root in roots:
        if root is None:
            continue
        candidate = Path(root).expanduser() / path
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve input path {value!r}")


def find_first(paths):
    for path in paths:
        if path is not None and Path(path).is_file():
            return Path(path).resolve()
    return None


class DosageSource:
    """Material ID to dosage rows, backed by NPZ or G2F memmaps."""

    def __init__(self, mapping, arrays, description):
        self.mapping = mapping
        self.arrays = arrays
        self.description = description

    @classmethod
    def from_npz(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            dosage_key = next((key for key in ("allele2_dosage", "dosage", "G") if key in archive), None)
            ids_key = next((key for key in ("material_ids", "ids", "Hybrid") if key in archive), None)
            if dosage_key is None or ids_key is None:
                raise ValueError(f"NPZ must contain dosage and material ID arrays: {path}")
            dosage = np.asarray(archive[dosage_key], dtype=np.float32)
            ids = np.asarray(archive[ids_key]).astype(str)
        if dosage.ndim != 2 or len(ids) != dosage.shape[0]:
            raise ValueError(f"Invalid dosage NPZ shape or IDs: {path}")
        mapping = {material: (0, index) for index, material in enumerate(ids)}
        return cls(mapping, [dosage], str(Path(path).resolve()))

    @classmethod
    def from_g2f_snp_root(cls, root):
        root = Path(root).expanduser().resolve()
        metadata = json.loads((root / "snp_all_meta.json").read_text(encoding="utf-8"))
        n_snps = int(metadata["n_snps"])
        dtype = np.dtype(metadata.get("dtype", "float32"))
        arrays = []
        mapping = {}
        for array_index, (memmap_name, index_name, n_hybrids) in enumerate(
            (
                ("hybrid_snp_train.memmap", "hybrid_snp_train_index.csv", int(metadata["n_train_hybrids"])),
                ("hybrid_snp_test.memmap", "hybrid_snp_test_index.csv", int(metadata["n_test_hybrids"])),
            )
        ):
            memmap_path = root / memmap_name
            index_path = root / index_name
            if not memmap_path.is_file() or not index_path.is_file():
                continue
            array = np.memmap(memmap_path, dtype=dtype, mode="r", shape=(n_hybrids, n_snps))
            index = pd.read_csv(index_path, low_memory=False)
            id_column = "Hybrid" if "Hybrid" in index.columns else next(
                (column for column in index.columns if column.lower() in {"hybrid", "material", "material_id"}),
                None,
            )
            if id_column is None:
                raise ValueError(f"No hybrid ID column in {index_path}")
            row_column = "row_index" if "row_index" in index.columns else None
            for position, material in enumerate(index[id_column].astype(str)):
                row = int(index.iloc[position][row_column]) if row_column else position
                mapping.setdefault(material, (len(arrays), row))
            arrays.append(array)
        if not arrays:
            raise FileNotFoundError(f"No G2F SNP memmaps found under {root}")
        return cls(mapping, arrays, str(root))

    def rows(self, materials):
        materials = pd.Series(materials).astype(str).tolist()
        missing = sorted({material for material in materials if material not in self.mapping})
        if missing:
            raise ValueError(f"Genotype IDs missing from dosage source, first IDs: {missing[:10]}")
        result = np.empty((len(materials), self.arrays[0].shape[1]), dtype=np.float32)
        for position, material in enumerate(materials):
            array_index, row = self.mapping[material]
            result[position] = np.asarray(self.arrays[array_index][row], dtype=np.float32)
        return result


def impute_and_standardize(matrix, means=None, scales=None):
    values = np.asarray(matrix, dtype=np.float32)
    if means is None:
        means = np.nanmean(values, axis=0)
    means = np.asarray(means, dtype=np.float32)
    means[~np.isfinite(means)] = 0.0
    values = np.where(np.isfinite(values), values, means[None, :])
    if scales is None:
        scales = np.std(values, axis=0)
    scales = np.asarray(scales, dtype=np.float32)
    scales[~np.isfinite(scales)] = 1.0
    scales[scales < 1e-8] = 1.0
    return (values - means[None, :]) / scales[None, :], means, scales


def genotype_basis(train_genotypes, maximum_components=20):
    """Return a dual-PCA basis that works when SNP count exceeds sample count."""
    standardized, means, scales = impute_and_standardize(train_genotypes)
    n_materials, n_snps = standardized.shape
    kernel = (standardized @ standardized.T) / max(n_snps, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    order = np.argsort(eigenvalues)[::-1]
    keep = [index for index in order if eigenvalues[index] > 1e-8][: min(maximum_components, n_materials)]
    if not keep:
        keep = [int(order[0])]
    eigenvalues = eigenvalues[keep].astype(np.float64)
    eigenvectors = eigenvectors[:, keep].astype(np.float64)
    scores = eigenvectors * np.sqrt(np.maximum(eigenvalues, 1e-12))[None, :]
    return {
        "train_standardized": standardized,
        "means": means,
        "scales": scales,
        "kernel": kernel,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "scores": scores,
    }


def project_genotype(matrix, basis):
    standardized, _, _ = impute_and_standardize(matrix, basis["means"], basis["scales"])
    cross = (standardized @ basis["train_standardized"].T) / max(basis["train_standardized"].shape[1], 1)
    return cross @ basis["eigenvectors"] / np.sqrt(np.maximum(basis["eigenvalues"], 1e-12))[None, :]


def environment_features(frame, feature_columns, means=None, scales=None):
    if not feature_columns:
        return np.zeros((len(frame), 1), dtype=np.float32), np.zeros(1), np.ones(1)
    values = frame[feature_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    return impute_and_standardize(values, means, scales)


def environment_basis(train_frame, feature_columns, environment_column):
    values, means, scales = environment_features(train_frame, feature_columns)
    labels = train_frame[environment_column].astype(str).to_numpy()
    unique_labels = pd.unique(labels).tolist()
    unique_values = np.vstack([values[np.flatnonzero(labels == label)[0]] for label in unique_labels])
    if unique_values.shape[1] == 1:
        return {"feature_columns": feature_columns, "means": means, "scales": scales, "labels": unique_labels, "components": np.zeros((1, 1)), "centers": np.zeros(1), "scores": np.zeros((len(unique_labels), 1))}
    centered = unique_values - unique_values.mean(axis=0, keepdims=True)
    _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
    q = min(5, components.shape[0], components.shape[1])
    components = components[:q]
    scores = centered @ components.T
    return {"feature_columns": feature_columns, "means": means, "scales": scales, "labels": unique_labels, "components": components, "centers": unique_values.mean(axis=0), "scores": scores}


def project_environment(frame, basis):
    values, _, _ = environment_features(frame, basis["feature_columns"], basis["means"], basis["scales"])
    if basis["components"].shape == (1, 1) and not basis["feature_columns"]:
        return np.zeros((len(frame), 1), dtype=np.float64)
    return (values - basis["centers"]) @ basis["components"].T


def ridge_fit(features, target, penalty):
    features = np.asarray(features, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[~np.isfinite(scale)] = 1.0
    scale[scale < 1e-8] = 1.0
    z = (features - center) / scale
    y_center = float(target.mean())
    lhs = z.T @ z + float(penalty) * np.eye(z.shape[1])
    coefficients = np.linalg.solve(lhs, z.T @ (target - y_center))

    def predict(new_features):
        new_z = (np.asarray(new_features, dtype=np.float64) - center) / scale
        return y_center + new_z @ coefficients

    return predict


def choose_score(metrics_row):
    macro = metrics_row["macro_pcc"]
    pooled = metrics_row["pooled_pcc"]
    return float(macro) if math.isfinite(macro) else float(pooled)


def fit_gblup(train, validation, test, material, environment, target, dosage):
    materials = train[material].astype(str).drop_duplicates().tolist()
    material_rows = dosage.rows(materials)
    basis = genotype_basis(material_rows)
    material_position = {name: index for index, name in enumerate(materials)}
    train_positions = train[material].astype(str).map(material_position).to_numpy()
    y_material = train.groupby(train[material].astype(str))[target].mean().reindex(materials).to_numpy(float)
    y_mean = float(np.mean(y_material))
    kernel = basis["kernel"]
    validation_standardized, _, _ = impute_and_standardize(
        dosage.rows(validation[material]), basis["means"], basis["scales"]
    )
    test_standardized, _, _ = impute_and_standardize(
        dosage.rows(test[material]), basis["means"], basis["scales"]
    )
    n_snps = basis["train_standardized"].shape[1]
    validation_cross = (validation_standardized @ basis["train_standardized"].T) / max(n_snps, 1)
    test_cross = (test_standardized @ basis["train_standardized"].T) / max(n_snps, 1)
    selected_lambda = None
    selected_predictor = None
    selected_validation = None
    for penalty in LAMBDA_GRID:
        alpha = np.linalg.solve(kernel + float(penalty) * np.eye(len(materials)), y_material - y_mean)
        validation_prediction = y_mean + validation_cross @ alpha
        validation_frame = validation[[environment, target]].copy()
        validation_frame["prediction"] = validation_prediction
        validation_metrics = metrics(validation_frame, environment, target, "prediction")
        score = choose_score(validation_metrics)
        if selected_validation is None or score > selected_validation["selection_score"]:
            selected_lambda = penalty
            selected_predictor = (y_mean, alpha)
            selected_validation = {**validation_metrics, "selection_score": score}
    y_mean, alpha = selected_predictor
    return y_mean + test_cross @ alpha, {"lambda": selected_lambda, "validation": selected_validation}


def _cg_solve(operator, right_hand_side):
    if cg is None or LinearOperator is None:
        raise ImportError("reaction_norm requires scipy. Install the package requirements first.")
    try:
        solution, info = cg(operator, right_hand_side, rtol=1e-6, atol=1e-8, maxiter=300)
    except TypeError:
        solution, info = cg(operator, right_hand_side, tol=1e-6, atol=1e-8, maxiter=300)
    if info != 0:
        raise RuntimeError(f"Conjugate-gradient reaction-norm solve did not converge: info={info}")
    return solution


def _fit_full_reaction_norm(train, material, environment, target, feature_columns, dosage, penalty, interaction_scale=1.0):
    """Fit the full Jarquín-style genomic reaction-norm kernel.

    The record-level covariance is
    K_g + interaction_scale * (K_g elementwise K_E), with an
    environmental fixed-effect design matrix.  The matrix-free path applies
    both kernels by aggregating records by material and environment, so the
    implementation does not replace the covariance with a PC truncation.
    """
    materials = train[material].astype(str).drop_duplicates().tolist()
    environments = train[environment].astype(str).drop_duplicates().tolist()
    material_position = {name: index for index, name in enumerate(materials)}
    environment_position = {name: index for index, name in enumerate(environments)}
    material_index = train[material].astype(str).map(material_position).to_numpy(dtype=int)
    environment_index = train[environment].astype(str).map(environment_position).to_numpy(dtype=int)

    genotype_raw = dosage.rows(materials)
    genotype_standardized, genotype_means, genotype_scales = impute_and_standardize(genotype_raw)
    n_materials, n_snps = genotype_standardized.shape
    genotype_kernel = (genotype_standardized @ genotype_standardized.T) / max(n_snps, 1)

    environment_rows, environment_means, environment_scales = environment_features(train, feature_columns)
    environment_vectors = np.vstack([
        environment_rows[np.flatnonzero(train[environment].astype(str).to_numpy() == label)[0]]
        for label in environments
    ])
    n_environment_features = environment_vectors.shape[1]
    environment_kernel = (environment_vectors @ environment_vectors.T) / max(n_environment_features, 1)
    if not np.isfinite(environment_kernel).all():
        environment_kernel = np.nan_to_num(environment_kernel, nan=0.0)

    n_records = len(train)
    fixed_effects = np.column_stack([np.ones(n_records), environment_rows]).astype(float)
    y = train[target].to_numpy(dtype=float)

    kg_records = genotype_kernel[np.ix_(material_index, material_index)]
    ke_records = environment_kernel[np.ix_(environment_index, environment_index)]
    if n_records <= 5000:
        covariance = kg_records + float(interaction_scale) * (kg_records * ke_records)
        system = covariance + float(penalty) * np.eye(n_records)

        def solve(rhs):
            return np.linalg.solve(system, rhs)
    else:
        def matvec(vector):
            by_material = np.bincount(material_index, weights=vector, minlength=n_materials)
            main_effect = genotype_kernel @ by_material
            interaction_values = np.zeros((n_materials, len(environments)), dtype=float)
            np.add.at(interaction_values, (material_index, environment_index), vector)
            interaction_effect = genotype_kernel @ interaction_values @ environment_kernel.T
            return main_effect[material_index] + float(interaction_scale) * interaction_effect[material_index, environment_index] + float(penalty) * vector

        operator = LinearOperator((n_records, n_records), matvec=matvec, dtype=np.float64)

        def solve(rhs):
            return _cg_solve(operator, np.asarray(rhs, dtype=float))

    inverse_y = solve(y)
    inverse_x = np.column_stack([solve(fixed_effects[:, column]) for column in range(fixed_effects.shape[1])])
    beta = np.linalg.lstsq(
        fixed_effects.T @ inverse_x,
        fixed_effects.T @ inverse_y,
        rcond=None,
    )[0]
    alpha = inverse_y - inverse_x @ beta
    return {
        "materials": materials,
        "environments": environments,
        "material_position": material_position,
        "environment_position": environment_position,
        "genotype_standardized": genotype_standardized,
        "genotype_means": genotype_means,
        "genotype_scales": genotype_scales,
        "environment_vectors": environment_vectors,
        "environment_means": environment_means,
        "environment_scales": environment_scales,
        "genotype_kernel": genotype_kernel,
        "environment_kernel": environment_kernel,
        "train_material_index": material_index,
        "train_environment_index": environment_index,
        "fixed_effect_beta": beta,
        "alpha": alpha,
        "feature_columns": list(feature_columns),
        "penalty": float(penalty),
        "interaction_scale": float(interaction_scale),
        "n_records": int(n_records),
        "solver": "direct" if n_records <= 5000 else "matrix_free_conjugate_gradient",
    }


def _predict_full_reaction_norm(model, frame, material, environment, dosage):
    genotype_raw = dosage.rows(frame[material])
    genotype_standardized, _, _ = impute_and_standardize(
        genotype_raw, model["genotype_means"], model["genotype_scales"]
    )
    n_snps = model["genotype_standardized"].shape[1]
    genotype_cross = (genotype_standardized @ model["genotype_standardized"].T) / max(n_snps, 1)

    environment_values, _, _ = environment_features(
        frame,
        model["feature_columns"],
        model["environment_means"],
        model["environment_scales"],
    )
    environment_cross = (environment_values @ model["environment_vectors"].T) / max(model["environment_vectors"].shape[1], 1)
    fixed_effects = np.column_stack([np.ones(len(frame)), environment_values]).astype(float)
    prediction = fixed_effects @ model["fixed_effect_beta"]
    train_material_index = model["train_material_index"]
    train_environment_index = model["train_environment_index"]
    alpha = model["alpha"]
    chunk_size = 512
    for start in range(0, len(frame), chunk_size):
        stop = min(start + chunk_size, len(frame))
        cross = genotype_cross[start:stop][:, train_material_index]
        cross += model["interaction_scale"] * cross * environment_cross[start:stop][:, train_environment_index]
        prediction[start:stop] += cross @ alpha
    return prediction


def fit_reaction_norm(train, validation, test, material, environment, target, feature_columns, dosage, tune_parameters=True):
    """Fit the full Jarquín reaction-norm covariance model.

    The helper uses the complete genomic relationship matrix and the
    Hadamard-product GxE covariance.  Its generalized-kernel solve is direct
    for small FIP tasks and matrix-free for large G2F tasks.
    """
    selected = None
    interaction_scales = (0.25, 1.0, 4.0) if tune_parameters else (1.0,)
    penalties = LAMBDA_GRID if tune_parameters else (1.0,)
    for interaction_scale in interaction_scales:
        for penalty in penalties:
            model = _fit_full_reaction_norm(
                train,
                material,
                environment,
                target,
                feature_columns,
                dosage,
                penalty,
                interaction_scale=interaction_scale,
            )
            validation_prediction = _predict_full_reaction_norm(
                model, validation, material, environment, dosage
            )
            validation_frame = validation[[environment, target]].copy()
            validation_frame["prediction"] = validation_prediction
            validation_metrics = metrics(
                validation_frame, environment, target, "prediction"
            )
            selection_score = choose_score(validation_metrics)
            candidate = {
                "model": model,
                "interaction_scale": interaction_scale,
                "lambda": penalty,
                "validation": {
                    **validation_metrics,
                    "selection_score": selection_score,
                },
            }
            if selected is None or selection_score > selected["validation"]["selection_score"]:
                selected = candidate
    model = selected["model"]
    prediction = _predict_full_reaction_norm(
        model, test, material, environment, dosage
    )
    metadata = {
        "model_form": "full Jarquín-style covariance K_g + rho*(K_g elementwise K_e)",
        "environment_covariance": "standardized environmental covariates W=Omega Omega^T / q",
        "rho_gxe_over_g": selected["interaction_scale"],
        "lambda": selected["lambda"],
        "solver": model["solver"],
        "validation": selected["validation"],
        "n_training_materials": int(len(model["materials"])),
        "n_training_environments": int(len(model["environments"])),
        "n_environment_features": int(model["environment_vectors"].shape[1]),
        "feature_columns": list(feature_columns),
        "parameter_tuning": "validation" if tune_parameters else "fixed_rho_1_lambda_1_for_large_G2F_runs",
    }
    return prediction, metadata

def fit_task_methods(train, validation, test, material, environment, target, feature_columns, dosage, methods, tune_reaction_norm=True):
    train = train.copy()
    validation = validation.copy()
    test = test.copy()
    train[target] = pd.to_numeric(train[target], errors="raise")
    validation[target] = pd.to_numeric(validation[target], errors="raise")
    test[target] = pd.to_numeric(test[target], errors="raise")
    predictions = {}
    metadata = {}
    if "genotype_mean" in methods:
        means = train.groupby(train[material].astype(str))[target].mean()
        predictions["genotype_mean"] = test[material].astype(str).map(means).to_numpy(float)
        metadata["genotype_mean"] = {"matched_test_records": int(np.isfinite(predictions["genotype_mean"]).sum())}
    if "GBLUP" in methods:
        predictions["GBLUP"], metadata["GBLUP"] = fit_gblup(train, validation, test, material, environment, target, dosage)
    if "reaction_norm" in methods:
        predictions["reaction_norm"], metadata["reaction_norm"] = fit_reaction_norm(train, validation, test, material, environment, target, feature_columns, dosage, tune_parameters=tune_reaction_norm)
    return train, validation, test, predictions, metadata


def select_train_variable_environment_columns(frame, environment_column, candidate_columns):
    """Match the original FIP train-only all-missing/zero-variance filter."""
    unique = frame[[environment_column, *candidate_columns]].drop_duplicates(environment_column)
    retained = []
    dropped = []
    for column in candidate_columns:
        values = pd.to_numeric(unique[column], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if len(finite) == 0 or float(np.std(finite, ddof=0)) <= 1e-12:
            dropped.append(column)
        else:
            retained.append(column)
    return retained, dropped


def select_environment_columns(frame, excluded):
    columns = []
    for column in frame.columns:
        if column in excluded:
            continue
        lower = str(column).lower()
        if lower.startswith(("weather_", "soil_", "env_", "temperature_", "humidity_", "precipitation_", "irradiance_")):
            if pd.api.types.is_numeric_dtype(frame[column]) or pd.to_numeric(frame[column], errors="coerce").notna().any():
                columns.append(column)
    return columns


def write_task_outputs(work, dataset, task_id, task_info, train, validation, test, material, environment, target, predictions, metadata):
    task_dir = work / "results" / dataset / f"task_{task_id}"
    task_dir.mkdir(parents=True, exist_ok=True)
    prediction_rows = []
    summary_rows = []
    for method, values in predictions.items():
        frame = test[[material, environment, target]].copy()
        frame["dataset"] = dataset
        frame["task_id"] = str(task_id)
        frame["trait"] = str(task_info.get("trait", ""))
        frame["scenario"] = str(task_info.get("scenario", ""))
        frame["method"] = method
        frame["observed"] = frame[target]
        frame["prediction"] = values
        frame = frame.rename(columns={material: "material_id", environment: "environment_id"})
        prediction_rows.append(frame[["dataset", "task_id", "trait", "scenario", "method", "material_id", "environment_id", "observed", "prediction"]])
        scored = metrics(frame, "environment_id", "observed", "prediction")
        summary_rows.append({"dataset": dataset, "task_id": str(task_id), "trait": str(task_info.get("trait", "")), "scenario": str(task_info.get("scenario", "")), "target_environment": str(task_info.get("target_environment", "")), "fold": str(task_info.get("fold", "")), "method": method, **scored, "selected_lambda": metadata.get(method, {}).get("lambda", ""), "phenotype_resolution": str(task_info.get("phenotype_resolution", "")), "phenotype_renamed_from": str(task_info.get("phenotype_renamed_from", ""))})
    pd.concat(prediction_rows, ignore_index=True).to_csv(task_dir / "predictions_test.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(task_dir / "metrics.csv", index=False)
    audit = {
        "dataset": dataset,
        "task_id": str(task_id),
        "task": task_info,
        "train_records": int(len(train)),
        "validation_records": int(len(validation)),
        "test_records": int(len(test)),
        "train_materials": int(train[material].astype(str).nunique()),
        "validation_materials": int(validation[material].astype(str).nunique()),
        "test_materials": int(test[material].astype(str).nunique()),
        "train_environments": sorted(train[environment].astype(str).unique().tolist()),
        "validation_environments": sorted(validation[environment].astype(str).unique().tolist()),
        "test_environments": sorted(test[environment].astype(str).unique().tolist()),
        "fit_uses": "train_only",
        "validation_uses": "lambda_selection_only",
        "methods": metadata,
    }
    (task_dir / "split_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    (task_dir / "COMPLETE").write_text("PASS\n", encoding="utf-8")
    return summary_rows


def load_completed_task_metrics(work, dataset, methods_by_task):
    """Reuse completed task outputs so a cancelled Slurm run can resume."""
    summary = []
    completed = set()
    root = work / "results" / dataset
    for task_id, required_methods in methods_by_task.items():
        task_dir = root / f"task_{task_id}"
        complete_marker = task_dir / "COMPLETE"
        metrics_path = task_dir / "metrics.csv"
        if not complete_marker.is_file() or not metrics_path.is_file():
            continue
        try:
            metrics = pd.read_csv(metrics_path)
        except Exception:
            continue
        observed_methods = set(metrics.get("method", pd.Series(dtype=str)).astype(str))
        if not set(required_methods).issubset(observed_methods):
            continue
        completed.add(str(task_id))
        summary.extend(metrics.to_dict(orient="records"))
    return completed, summary


def fip_roots(fip_root, explicit):
    if explicit:
        return [Path(explicit).expanduser().resolve()]
    candidates = [fip_root / "data", fip_root, fip_root.parent, fip_root.parent.parent, fip_root.parent.parent.parent, Path.home() / "g+e"]
    expanded = list(candidates)
    for candidate in candidates:
        candidate = Path(candidate)
        for name in ("GEPNet_FIP_reproducibility_v1", "GEPNet-v1.2.0", "GEPNet_MacroPCC_test_v1"):
            expanded.append(candidate / name)
    result = []
    for candidate in expanded:
        candidate = candidate.expanduser().resolve()
        if (candidate / "wheat_preparation").is_dir() and candidate not in result:
            result.append(candidate)
    return result


def resolve_fip_split(roots, relative):
    relative = Path(str(relative))
    for root in roots:
        candidate = relative if relative.is_absolute() else root / relative
        if (candidate / "train.csv").is_file() and (candidate / "test.csv").is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"FIP split not found for {relative}. Checked roots {roots}")


def fip_inputs(args, work):
    fip_root = Path(args.fip_root).expanduser().resolve()
    manifest_path = fip_root / "config/fip_task_manifest_with_height_max_growth_rate.csv"
    manifest = pd.read_csv(manifest_path, dtype=str, low_memory=False)
    manifest = manifest[manifest["scenario"].isin(["ENV", "G_AND_E"]) & manifest["available"].str.lower().eq("true")].copy()
    roots = fip_roots(fip_root, args.fip_data_root)
    environment_path = find_first([args.fip_environment_csv] if args.fip_environment_csv else [root / "wheat_preparation/server_ready/environment_features_raw.csv" for root in roots])
    environment_schema_path = find_first([args.fip_environment_schema] if args.fip_environment_schema else [root / "wheat_preparation/server_ready/environment_feature_schema.json" for root in roots])
    dosage_path = find_first([args.fip_dosage] if args.fip_dosage else [root / "wheat_preparation/server_ready/genotype_mapped_only/genotype_allele2_count.npz" for root in roots])
    if environment_path is None or dosage_path is None:
        raise FileNotFoundError("FIP environment CSV or dosage NPZ was not found. Pass --fip-environment-csv and --fip-dosage.")
    dosage = DosageSource.from_npz(dosage_path)
    environment_table = pd.read_csv(environment_path, low_memory=False)
    environment_table["environment_id"] = environment_table["environment_id"].astype(str)
    schema_columns = None
    if environment_schema_path is not None:
        schema = json.loads(environment_schema_path.read_text(encoding="utf-8"))
        schema_columns = [str(column) for column in schema.get("numeric_feature_columns", [])]
        missing_schema_columns = [column for column in schema_columns if column not in environment_table.columns]
        if missing_schema_columns:
            raise ValueError(
                "FIP environment table is missing schema-defined features, "
                f"including {missing_schema_columns[:10]}"
            )
    methods_by_task = {
        str(row["task_id"]): (ENV_METHODS if row["scenario"] == "ENV" else G_AND_E_METHODS)
        for _, row in manifest.iterrows()
    }
    completed, summary = load_completed_task_metrics(work, "FIP", methods_by_task)
    total = len(manifest)
    print(f"[FIP] total tasks={total}, reusable completed={len(completed)}", flush=True)
    for position, (_, task) in enumerate(manifest.iterrows(), start=1):
        task_id = str(task["task_id"])
        if args.fip_task_ids and task_id not in set(args.fip_task_ids.split(",")):
            continue
        if task_id in completed:
            print(f"[FIP] {position}/{total} task={task_id} skipped, COMPLETE exists", flush=True)
            continue
        print(f"[FIP] {position}/{total} task={task_id} started", flush=True)
        split_dir = resolve_fip_split(roots, task["split_dir"])
        train = pd.read_csv(split_dir / "train.csv", low_memory=False)
        validation = pd.read_csv(split_dir / "validation.csv", low_memory=False)
        test = pd.read_csv(split_dir / "test.csv", low_memory=False)
        candidate_columns = schema_columns if schema_columns is not None else [column for column in environment_table.columns if column != "environment_id"]
        environment_columns = [column for column in candidate_columns if column in environment_table.columns and pd.to_numeric(environment_table[column], errors="coerce").notna().any()]
        keep = ["environment_id", *environment_columns]
        # Some frozen FIP records already carry one or more environment
        # columns. Drop those copies before merging the canonical table so
        # Pandas cannot silently rename them with _x/_y suffixes.
        def remove_existing_environment_columns(frame):
            overlap = [column for column in environment_columns if column in frame.columns]
            return frame.drop(columns=overlap) if overlap else frame

        train = remove_existing_environment_columns(train)
        validation = remove_existing_environment_columns(validation)
        test = remove_existing_environment_columns(test)
        train = train.merge(environment_table[keep], on="environment_id", how="left")
        validation = validation.merge(environment_table[keep], on="environment_id", how="left")
        test = test.merge(environment_table[keep], on="environment_id", how="left")
        environment_columns = [
            column for column in environment_columns
            if column in train.columns and column in validation.columns and column in test.columns
        ]
        environment_columns, dropped_environment_columns = select_train_variable_environment_columns(
            train, "environment_id", environment_columns
        )
        methods = ENV_METHODS if task["scenario"] == "ENV" else G_AND_E_METHODS
        _, _, _, predictions, metadata = fit_task_methods(train, validation, test, "material_id", "environment_id", "phenotype", environment_columns, dosage, methods)
        info = {key: task.get(key, "") for key in ("trait", "scenario", "target_environment", "fold", "split_task_id", "split_dir")}
        info["retained_environment_features"] = environment_columns
        info["dropped_train_constant_environment_features"] = dropped_environment_columns
        summary.extend(write_task_outputs(work, "FIP", task_id, info, train, validation, test, "material_id", "environment_id", "phenotype", predictions, metadata))
        print(f"[FIP] {position}/{total} task={task_id} completed", flush=True)
    return summary


def resolve_trait_column(frame, trait, task=None):
    if task is not None:
        for key in ("phenotype_col", "target_col", "trait_column"):
            candidate = str(task.get(key, ""))
            if candidate and candidate in frame.columns:
                return candidate
    candidate = find_trait_column(frame.columns, trait)
    if candidate is not None:
        return candidate
    numeric = [column for column in frame.columns if column not in {"Hybrid", "Env", "Year", "Location"} and pd.api.types.is_numeric_dtype(frame[column])]
    if len(numeric) == 1:
        return numeric[0]
    raise KeyError(f"Could not identify phenotype column for trait {trait}: {list(frame.columns)}")



def discover_g2f_trait_master(benchmark_root, explicit=None):
    candidates = []
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"G2F five-trait master not found: {path}")
        candidates.append(path)
    benchmark_root = Path(benchmark_root).expanduser().resolve()
    if len(benchmark_root.parents) >= 3:
        candidates.append(benchmark_root.parents[2] / "data/paper109/exgep_training_master_paper109_no_genotype.csv")
    candidates.append(benchmark_root / "data/paper109/exgep_training_master_paper109_no_genotype.csv")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def resolve_g2f_master_for_trait(master_path, benchmark_root, trait, trait_master_root=None):
    """Prefer the frozen trait-specific master when a task path is generic."""
    trait = str(trait).strip().upper()
    if trait not in {"GY", "PH", "FT", "GTW", "GM"}:
        return master_path
    candidates = [Path(master_path).with_name(f"{trait}.csv")]
    if trait_master_root:
        root = Path(trait_master_root).expanduser().resolve()
        trait_dir = root / TRAIT_MASTER_SUBDIR.get(trait, trait.lower())
        candidates[:0] = [
            root / "training_master.csv",
            trait_dir / "training_master.csv",
            trait_dir / "production_model_input_master.csv",
            trait_dir / "historical_master.csv",
            trait_dir / "external2022_master.csv",
            root / f"{trait}.csv",
        ]
    candidates.append(Path(benchmark_root) / "control" / "trait_masters" / f"{trait}.csv")
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if not candidate.is_file():
            continue
        if candidate.stem.upper() == trait:
            return candidate
        header = pd.read_csv(candidate, nrows=0, low_memory=False)
        if find_trait_column(header.columns, trait) is not None:
            return candidate
    return master_path


def add_g2f_trait_columns(frame, trait_master, trait, trait_master_path=None):
    """Add a missing G2F trait from an external trait master by row identity.

    The supplemental master may itself keep the trait under a mislabelled
    ``Yield_Mg_ha`` column, so its column is resolved with the same
    physiological checks used for task masters and always renamed to the
    canonical trait column before the join.
    """
    if trait_master is None:
        return frame
    canonical = TRAIT_SPECS.get(str(trait).strip().upper(), {}).get("column")
    if canonical and canonical in frame.columns:
        return frame
    if find_trait_column(frame.columns, trait) is not None:
        return frame
    try:
        resolution = resolve_phenotype_source(trait_master, trait, master_path=trait_master_path)
    except TraitResolutionError as error:
        print(f"[G2F] external master cannot supply trait={trait}: {error}", flush=True)
        return frame
    candidate = resolution["column"]
    target_name = canonical or candidate
    if candidate == target_name:
        target_name = f"__external__{trait}"
    frame = standardize_identity_columns(frame)
    trait_master = standardize_identity_columns(trait_master)
    trait_master = trait_master.rename(columns={candidate: target_name})
    key_sets = []
    for key in ("source_row_id", "source_row_index"):
        if key in frame.columns and key in trait_master.columns:
            key_sets.append([key])
    for keys in (("Env", "Year", "Hybrid"), ("Location", "Year", "Hybrid"), ("Env", "Hybrid")):
        if all(key in frame.columns and key in trait_master.columns for key in keys):
            key_sets.append(list(keys))
    best_match = 0
    best_values = None
    best_keys = None
    for keys in key_sets:
        left = normalized_join_values(frame, keys)
        right = normalized_join_values(trait_master, keys)
        right[target_name] = trait_master[target_name].to_numpy()
        left["__g2f_occurrence__"] = left.groupby(keys, dropna=False, sort=False).cumcount()
        right["__g2f_occurrence__"] = right.groupby(keys, dropna=False, sort=False).cumcount()
        right["__g2f_source_match__"] = 1
        left["__g2f_row_order__"] = np.arange(len(left))
        merge_keys = [*keys, "__g2f_occurrence__"]
        matched = left.merge(
            right[[*merge_keys, target_name, "__g2f_source_match__"]],
            on=merge_keys,
            how="left",
            sort=False,
        ).sort_values("__g2f_row_order__")
        nmatch = int(matched["__g2f_source_match__"].fillna(0).sum())
        if nmatch > best_match:
            best_match = nmatch
            best_values = matched[target_name].to_numpy()
            best_keys = keys
    if best_match > 0:
        out = frame.copy()
        out[target_name] = best_values
        print(
            f"[G2F] joined trait={trait} column={candidate}->{target_name} "
            f"using keys={best_keys} with matched_rows={best_match}/{len(frame)}",
            flush=True,
        )
        return out
    if len(frame) == len(trait_master):
        identity_keys = [key for key in ("Env", "Year", "Hybrid", "Location") if key in frame.columns and key in trait_master.columns]
        if identity_keys:
            left = normalized_join_values(frame, identity_keys)
            right = normalized_join_values(trait_master, identity_keys)
            if all(left[key].tolist() == right[key].tolist() for key in identity_keys):
                out = frame.copy()
                out[target_name] = trait_master[target_name].to_numpy()
                print(f"[G2F] joined trait={trait} column={candidate}->{target_name} by verified row order", flush=True)
                return out
    raise ValueError(f"Could not match G2F trait={trait} column={candidate} to task rows")


def g2f_inputs(args, work):
    benchmark_root = Path(args.g2f_benchmark_root).expanduser().resolve()
    manifest_path = benchmark_root / "control/task_manifest_190.csv"
    manifest = pd.read_csv(manifest_path, dtype=str, low_memory=False)
    manifest = manifest[manifest["scheme"].isin(["ENV", "G_AND_E"])].copy()
    if args.g2f_task_ids:
        selected_ids = set(args.g2f_task_ids.split(","))
        manifest = manifest[manifest["global_index"].isin(selected_ids)]
    dosage = DosageSource.from_npz(args.g2f_dosage_npz) if args.g2f_dosage_npz else DosageSource.from_g2f_snp_root(args.g2f_snp_root)
    trait_master_path = discover_g2f_trait_master(benchmark_root, args.g2f_master_csv)
    if trait_master_path:
        print(f"[G2F] trait master={trait_master_path}", flush=True)
    else:
        print("[G2F] no five-trait master found, using task master columns", flush=True)
    methods_by_task = {
        str(row["global_index"]): (ENV_METHODS if row["scheme"] == "ENV" else G_AND_E_METHODS)
        for _, row in manifest.iterrows()
    }
    completed, summary = load_completed_task_metrics(work, "G2F", methods_by_task)
    trait_by_task = {str(row["global_index"]): str(row.get("trait", "")) for _, row in manifest.iterrows()}
    stale = set()
    for task_id in sorted(completed):
        reusable, reason = g2f_completed_task_is_valid(work, task_id, trait_by_task.get(task_id, ""))
        if reusable:
            if reason.startswith("legacy completion"):
                print(f"[G2F] task={task_id} reusing {reason}", flush=True)
        else:
            stale.add(task_id)
            print(f"[G2F] task={task_id} recomputing: {reason}", flush=True)
    completed = completed - stale
    if stale:
        summary = [row for row in summary if str(row.get("task_id")) not in stale]
        print(f"[G2F] {len(stale)} completed tasks lack verified trait provenance and will be recomputed: {sorted(stale)[:10]}", flush=True)
    total = len(manifest)
    print(f"[G2F] total tasks={total}, reusable completed={len(completed)}", flush=True)
    for position, (_, task) in enumerate(manifest.iterrows(), start=1):
        task_id = str(task["global_index"])
        if task_id in completed:
            print(f"[G2F] {position}/{total} task={task_id} skipped, COMPLETE exists", flush=True)
            continue
        print(f"[G2F] {position}/{total} task={task_id} started", flush=True)
        master_path = resolve_path(task["master_csv"], benchmark_root)
        split_path = resolve_path(task["split_csv"], benchmark_root)
        split = pd.read_csv(split_path, low_memory=False)
        task_master = pd.read_csv(master_path, low_memory=False)
        if len(task_master) != len(split):
            raise ValueError(f"G2F task master/split row mismatch for task {task['global_index']}")
        trait = str(task.get("trait", "")).strip().upper()
        hints = [str(task.get(key, "")) for key in ("phenotype_col", "target_col", "trait_column")]
        master, resolution = prepare_g2f_task_master(
            task_master,
            master_path,
            trait,
            benchmark_root,
            trait_master_path=trait_master_path,
            trait_master_root=args.g2f_trait_master_root,
            hints=hints,
            task_id=task_id,
        )
        if resolution["renamed_from"]:
            print(
                f"[G2F] task={task_id} trait={trait} phenotype column {resolution['renamed_from']!r} "
                f"renamed to {resolution['canonical']!r} (reason={resolution['reason']})",
                flush=True,
            )
        roles = split["split"].astype(str)
        train = master.loc[roles.eq("train").to_numpy()].reset_index(drop=True)
        validation = master.loc[roles.eq("inner_validation").to_numpy()].reset_index(drop=True)
        test = master.loc[roles.eq("target_test").to_numpy()].reset_index(drop=True)
        material = "Hybrid"
        environment = "Env"
        target = resolution["canonical"]
        environment_columns = select_environment_columns(train, {material, environment, target, "Year", "Location"})
        environment_columns, dropped_environment_columns = select_train_variable_environment_columns(
            train, environment, environment_columns
        )
        methods = ENV_METHODS if str(task["scheme"]) == "ENV" else G_AND_E_METHODS
        _, _, _, predictions, metadata = fit_task_methods(train, validation, test, material, environment, target, environment_columns, dosage, methods, tune_reaction_norm=False)
        info = {key: task.get(key, "") for key in ("trait", "scheme", "generalization", "split_key", "target_label", "global_index")}
        info["scenario"] = task.get("scheme", "")
        info["retained_environment_features"] = environment_columns
        info["dropped_train_constant_environment_features"] = dropped_environment_columns
        info["phenotype_column"] = resolution["canonical"]
        info["phenotype_renamed_from"] = resolution["renamed_from"]
        info["phenotype_resolution"] = resolution["reason"]
        info["phenotype_resolution_detail"] = resolution["detail"]
        info["phenotype_statistics"] = resolution["statistics"]
        info["phenotype_dropped_columns"] = resolution.get("dropped_columns", [])
        info["trait_master_used"] = resolution["master_used"]
        info["trait_master_sha256"] = sha256_file(resolution["master_used"])
        summary.extend(write_task_outputs(work, "G2F", str(task["global_index"]), info, train, validation, test, material, environment, target, predictions, metadata))
        print(f"[G2F] {position}/{total} task={task_id} completed", flush=True)
    write_trait_provenance(work)
    return summary


def g2f_completed_task_is_valid(work, task_id, trait):
    """Decide whether a stored G2F task may be reused.

    A task is reusable when its split audit records the canonical trait column and a
    resolution reason.  Completions written before that provenance existed are accepted
    only when their stored test observations themselves pass the trait window, so an old
    result that scored the wrong column is recomputed instead of silently reused.
    Returns ``(reusable, reason)``.
    """
    audit_path = Path(work) / "results" / "G2F" / f"task_{task_id}" / "split_audit.json"
    if not audit_path.is_file():
        return False, "no split audit"
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    except Exception:
        return False, "unreadable split audit"
    task = audit.get("task", {}) if isinstance(audit, dict) else {}
    canonical = TRAIT_SPECS.get(str(trait).strip().upper(), {}).get("column")
    if canonical and task.get("phenotype_column") == canonical and task.get("phenotype_resolution"):
        return True, "recorded phenotype provenance"
    predictions_path = audit_path.parent / "predictions_test.csv"
    if not predictions_path.is_file():
        return False, "no stored test predictions"
    try:
        observed = pd.read_csv(predictions_path, usecols=["observed"])["observed"]
    except Exception:
        return False, "unreadable stored test predictions"
    compatible, detail = trait_compatibility(trait, observed)
    if compatible:
        return True, f"legacy completion, observed test values match the trait ({detail})"
    return False, f"legacy completion, observed test values do not match {trait} ({detail})"


def prepare_g2f_task_master(task_master, master_path, trait, benchmark_root, trait_master_path=None, trait_master_root=None, hints=(), task_id=""):
    """Resolve the trait column for one task, falling back to an external trait master.

    Returns ``(frame_with_canonical_trait_column, resolution)`` where ``resolution``
    records which column was used, why, and which master supplied it.
    """
    trait = str(trait).strip().upper()
    tag = f"task={task_id} trait={trait}" if task_id else f"trait={trait}"
    try:
        resolution = resolve_phenotype_source(
            task_master,
            trait,
            master_path=master_path,
            yield_reference=load_g2f_yield_reference(task_master, master_path),
            hints=hints,
        )
        master = task_master
        master_used = master_path
    except TraitResolutionError as local_error:
        selected_path = resolve_g2f_master_for_trait(master_path, benchmark_root, trait, trait_master_root)
        supplemental = None
        master_used = None
        if Path(selected_path) != Path(master_path):
            supplemental = pd.read_csv(selected_path, low_memory=False)
            master_used = selected_path
        elif trait_master_path is not None and Path(trait_master_path).is_file():
            supplemental = pd.read_csv(trait_master_path, low_memory=False)
            master_used = trait_master_path
        if supplemental is None:
            raise
        print(
            f"[G2F] {tag} task master lacks a usable trait column ({str(local_error).splitlines()[0]}); "
            f"trying external trait master={master_used}",
            flush=True,
        )
        master = add_g2f_trait_columns(task_master, supplemental, trait, trait_master_path=master_used)
        try:
            resolution = resolve_phenotype_source(master, trait, master_path=master_used, hints=hints)
        except TraitResolutionError as external_error:
            print(f"[G2F] {tag} external trait master did not help: {external_error}", flush=True)
            raise local_error
        if resolution["column"] == resolution["canonical"]:
            resolution["reason"] = f"external_trait_master_join:{resolution['reason']}"
    master, dropped = drop_conflicting_phenotype_columns(master, trait, resolution["column"])
    if dropped:
        print(f"[G2F] {tag} dropped incompatible phenotype columns {dropped} from the task master", flush=True)
    if resolution["renamed_from"]:
        master = master.rename(columns={resolution["column"]: resolution["canonical"]})
    resolution["dropped_columns"] = dropped
    resolution["master_used"] = str(master_used)
    return master, resolution


def drop_conflicting_phenotype_columns(frame, trait, keep):
    """Remove other-trait phenotype columns that cannot be the declared trait."""
    known_columns = {spec["column"] for spec in TRAIT_SPECS.values()}
    aliases = {alias for values in TRAIT_ALIASES.values() for alias in values}
    dropped = []
    for column in list(frame.columns):
        if str(column) == str(keep):
            continue
        normalized = normalized_column_name(column)
        if str(column) not in known_columns and normalized not in aliases:
            continue
        compatible, _ = trait_compatibility(trait, frame[column])
        if compatible:
            continue
        frame = frame.drop(columns=[column])
        dropped.append(str(column))
    return frame, dropped


def write_trait_provenance(work):
    """Rebuild g2f_trait_provenance.csv from per-task split audits (resume-safe)."""
    rows = []
    for audit_path in sorted((Path(work) / "results" / "G2F").glob("task_*/split_audit.json")):
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        task = audit.get("task", {})
        statistics = task.get("phenotype_statistics") or {}
        rows.append(
            {
                "task_id": audit.get("task_id", ""),
                "trait": task.get("trait", ""),
                "scheme": task.get("scheme", ""),
                "phenotype_column": task.get("phenotype_column", ""),
                "renamed_from": task.get("phenotype_renamed_from", ""),
                "resolution": task.get("phenotype_resolution", ""),
                "detail": task.get("phenotype_resolution_detail", ""),
                "n_records": statistics.get("n_records", ""),
                "n_finite": statistics.get("n_finite", ""),
                "min": statistics.get("min", ""),
                "q05": statistics.get("q05", ""),
                "median": statistics.get("median", ""),
                "q95": statistics.get("q95", ""),
                "max": statistics.get("max", ""),
                "master": task.get("trait_master_used", ""),
                "master_sha256": task.get("trait_master_sha256", ""),
            }
        )
    if rows:
        path = Path(work) / "g2f_trait_provenance.csv"
        pd.DataFrame(rows).sort_values(["trait", "task_id"]).to_csv(path, index=False)
        print(f"WROTE {path} rows={len(rows)}", flush=True)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--datasets", default="fip,g2f", help="Comma-separated subset of fip,g2f")
    parser.add_argument("--fip-root", type=Path)
    parser.add_argument("--fip-data-root", type=Path)
    parser.add_argument("--fip-dosage", type=Path)
    parser.add_argument("--fip-environment-csv", type=Path)
    parser.add_argument("--fip-environment-schema", type=Path)
    parser.add_argument("--g2f-benchmark-root", type=Path)
    parser.add_argument("--g2f-master-csv", type=Path, help="Original G2F five-trait master used when a task master lacks the requested trait")
    parser.add_argument("--g2f-trait-master-root", type=Path, help="Directory containing trait-specific G2F masters such as PH.csv")
    parser.add_argument("--g2f-snp-root", type=Path)
    parser.add_argument("--g2f-dosage-npz", type=Path)
    parser.add_argument("--fip-task-ids")
    parser.add_argument("--g2f-task-ids")
    args = parser.parse_args()
    args.work_dir = args.work_dir.expanduser().resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    datasets = {item.strip().lower() for item in args.datasets.split(",") if item.strip()}
    rows = []
    if "fip" in datasets:
        if args.fip_root is None:
            parser.error("--fip-root is required when fip is selected")
        rows.extend(fip_inputs(args, args.work_dir))
    if "g2f" in datasets:
        if args.g2f_benchmark_root is None:
            parser.error("--g2f-benchmark-root is required when g2f is selected")
        if args.g2f_dosage_npz is None and args.g2f_snp_root is None:
            parser.error("Pass --g2f-snp-root or --g2f-dosage-npz when g2f is selected")
        rows.extend(g2f_inputs(args, args.work_dir))
    if not rows:
        parser.error("No baseline rows were produced")
    summary = pd.DataFrame(rows)
    summary.to_csv(args.work_dir / "results_summary.csv", index=False)
    aggregate = summary.groupby(["dataset", "trait", "scenario", "method"], dropna=False).agg(
        n_tasks=("task_id", "nunique"), mean_macro_pcc=("macro_pcc", "mean"), sd_macro_pcc=("macro_pcc", "std"), mean_pooled_pcc=("pooled_pcc", "mean")
    ).reset_index()
    aggregate.to_csv(args.work_dir / "summary_by_dataset_trait_scenario.csv", index=False)
    (args.work_dir / "run_metadata.json").write_text(json.dumps({"datasets": sorted(datasets), "methods_env": ENV_METHODS, "methods_g_and_e": G_AND_E_METHODS, "fit_uses": "train_only", "validation_uses": "lambda_selection_only", "reaction_norm": "full Jarquín-style kernel with K_g plus K_g elementwise K_E and matrix-free CG for large tasks", "results_rows": int(len(summary))}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.work_dir / 'results_summary.csv'} rows={len(summary)}")


if __name__ == "__main__":
    main()
