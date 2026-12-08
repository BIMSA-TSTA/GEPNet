"""Read only the frozen historical training partition for each G2F GWAS task."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FULL_PANEL_MARKERS = 427_478
G_AND_E_RUN_IDS = {"GY": 10, "PH": 21, "FT": 32, "GTW": 43, "GM": 54}


@dataclass(frozen=True)
class TrainInputs:
    y: np.ndarray
    environments: np.ndarray
    material_rows: np.ndarray
    genotype: np.memmap
    genotype_rows: np.ndarray
    marker_info: pd.DataFrame
    source_hashes: dict[str, str]
    audit: dict[str, Any]
    train_source_row_ids: np.ndarray
    train_hybrids: np.ndarray


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(512 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Invalid path in G2F canonical manifest: {relative!r}")
    return path


def select_task(canonical_root: Path, trait: str) -> tuple[Path, dict[str, str]]:
    if trait not in G_AND_E_RUN_IDS:
        raise ValueError(f"Unsupported G2F trait: {trait!r}")
    manifest = canonical_root / "run_manifest_55.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        matches = [
            row for row in csv.DictReader(stream)
            if row["trait"] == trait and row["scenario"] == "G_AND_E"
            and row["target_environment"] == "external2022"
        ]
    if len(matches) != 1 or int(matches[0]["run_id"]) != G_AND_E_RUN_IDS[trait]:
        raise ValueError(f"Cannot uniquely identify the frozen strict external2022 G_AND_E task for {trait}")
    return manifest, matches[0]


def partition_indices(path: Path, task: dict[str, str]) -> tuple[np.ndarray, int]:
    with np.load(path, allow_pickle=False) as split:
        if set(split.files) != {"train_idx", "validation_idx"}:
            raise ValueError(f"{path}: expected only historical train_idx and validation_idx")
        train = split["train_idx"]
        validation = split["validation_idx"]
    for role, indices in (("train", train), ("validation", validation)):
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) != int(task[f"{role}_n"]):
            raise ValueError(f"{path}: invalid shape, dtype or count for {role}_idx")
        if len(indices) == 0:
            raise ValueError(f"{path}: an empty split is not supported")
    combined = np.concatenate((train, validation))
    historical_n = len(combined)
    if not np.array_equal(np.sort(combined), np.arange(historical_n)):
        raise ValueError(f"{path}: train/validation positions overlap, repeat or leave historical records unassigned")
    return train.astype(np.int64, copy=False), historical_n


def read_training_rows(path: Path, train_idx: np.ndarray, historical_n: int) -> pd.DataFrame:
    training_positions = {int(position): i for i, position in enumerate(train_idx)}
    records: list[dict[str, str] | None] = [None] * len(train_idx)
    required_columns = ("source_row_id", "Hybrid", "Env", "target", "snp_row_index")
    observed_n = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required_columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} missing frozen columns: {sorted(missing)}")
        for position, row in enumerate(reader):
            observed_n += 1
            i = training_positions.get(position)
            if i is not None:
                records[i] = {name: row[name] for name in required_columns}
    if observed_n != historical_n or any(row is None for row in records):
        raise ValueError(f"{path}: historical record count {observed_n} does not match split count {historical_n}")
    train = pd.DataFrame.from_records(records, columns=required_columns)
    for name in required_columns:
        if train[name].isna().any() or train[name].eq("").any():
            raise ValueError(f"{path}: missing training value in {name}")
    if train["source_row_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate training source_row_id")
    if train["Env"].str.endswith("_2022").any():
        raise ValueError(f"{path}: external-2022 environment found in the historical training partition")
    return train


def integer_values(values: pd.Series, label: str) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError(f"{label}: expected finite integer indices")
    if np.any(numeric < 0) or np.any(numeric >= 2**63):
        raise ValueError(f"{label}: marker/hybrid indices are out of range")
    return numeric.astype(np.int64)


def load_genotype(snp_root: Path) -> tuple[np.memmap, pd.DataFrame, pd.Series, dict[str, str]]:
    metadata_path = snp_root / "snp_all_meta.json"
    index_path = snp_root / "hybrid_snp_train_index.csv"
    markers_path = snp_root / "snp_info.csv"
    dosage_path = snp_root / "hybrid_snp_train.memmap"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    n_markers = int(metadata["n_snps"])
    if n_markers != FULL_PANEL_MARKERS:
        raise ValueError(f"{metadata_path}: expected the {FULL_PANEL_MARKERS:,}-marker full panel, got {n_markers:,}")
    n_hybrids = int(metadata["n_train_hybrids"])
    dtype = np.dtype(metadata["dtype"])
    if dtype.kind != "f" or n_hybrids < 1:
        raise ValueError(f"{metadata_path}: invalid full-panel historical genotype shape/dtype")
    n_bytes = dosage_path.stat().st_size
    expected_bytes = n_hybrids * n_markers * dtype.itemsize
    if n_bytes != expected_bytes:
        raise ValueError(f"{dosage_path}: expected {expected_bytes:,} bytes, found {n_bytes:,}")

    index = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    if not {"row_index", "Hybrid"}.issubset(index.columns):
        raise ValueError(f"{index_path}: missing row_index or Hybrid")
    row_index = integer_values(index["row_index"], str(index_path))
    if not np.array_equal(np.sort(row_index), np.arange(n_hybrids)):
        raise ValueError(f"{index_path}: historical rows are not a permutation of the matrix row indices")
    if index["Hybrid"].eq("").any() or index["Hybrid"].duplicated().any():
        raise ValueError(f"{index_path}: missing or duplicate Hybrid IDs")

    marker_info = pd.read_csv(markers_path, dtype=str, keep_default_na=False)
    if "snp_index" not in marker_info.columns:
        raise ValueError(f"{markers_path}: missing the full-matrix snp_index column")
    marker_indices = integer_values(marker_info["snp_index"], str(markers_path))
    if not np.array_equal(marker_indices, np.arange(n_markers)):
        raise ValueError(f"{markers_path}: SNP rows are not in full-matrix column order")
    marker_info["snp_index"] = marker_indices

    genotype = np.memmap(dosage_path, mode="r", dtype=dtype, shape=(n_hybrids, n_markers))
    return genotype, marker_info, pd.Series(row_index, index=index["Hybrid"]), {
        "genotype_metadata": sha256(metadata_path),
        "genotype_hybrid_index": sha256(index_path),
        "genotype_marker_index": sha256(markers_path),
    }


def load_inputs(canonical_root: Path, snp_root: Path, trait: str) -> TrainInputs:
    canonical_root = canonical_root.resolve()
    snp_root = snp_root.resolve()
    manifest, task = select_task(canonical_root, trait)
    historical_path = canonical_path(canonical_root, task["historical_path"])
    split_path = canonical_path(canonical_root, task["split_npz"])
    train_idx, historical_n = partition_indices(split_path, task)
    train = read_training_rows(historical_path, train_idx, historical_n)
    genotype, markers, hybrid_index, source_hashes = load_genotype(snp_root)

    observed_index = train["Hybrid"].map(hybrid_index)
    if observed_index.isna().any():
        missing = train.loc[observed_index.isna(), "Hybrid"].drop_duplicates().head(8).tolist()
        raise ValueError(f"{trait}: training Hybrid IDs absent from the full historical dosage index: {missing}")
    expected_index = integer_values(train["snp_row_index"], str(historical_path))
    observed_index = observed_index.to_numpy(dtype=np.int64)
    if not np.array_equal(observed_index, expected_index):
        first = int(np.flatnonzero(observed_index != expected_index)[0])
        raise ValueError(
            f"{trait}: matrix row mismatch at {train.iloc[first]['source_row_id']} "
            f"({train.iloc[first]['Hybrid']}): frozen {expected_index[first]}, full matrix {observed_index[first]}"
        )
    genotype_rows, material_rows = np.unique(observed_index, return_inverse=True)

    y_raw = pd.to_numeric(train["target"], errors="raise").to_numpy(dtype=np.float64)
    scale = float(y_raw.std(ddof=0))
    if not np.isfinite(y_raw).all() or not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{trait}: training phenotype is nonfinite or invariant")
    mean = float(y_raw.mean())
    environments = train["Env"].to_numpy(dtype=str)
    source_hashes.update({"manifest": sha256(manifest), "historical_csv": sha256(historical_path), "split_npz": sha256(split_path)})
    return TrainInputs(
        y=(y_raw - mean) / scale,
        environments=environments,
        material_rows=material_rows,
        genotype=genotype,
        genotype_rows=genotype_rows,
        marker_info=markers,
        source_hashes=source_hashes,
        audit={
            "trait": trait,
            "run_id": int(task["run_id"]),
            "source_task_id": task["source_task_id"],
            "scenario": task["scenario"],
            "target_environment": task["target_environment"],
            "seed": int(task["seed"]),
            "historical_manifest": str(manifest),
            "historical_csv": str(historical_path),
            "split_npz": str(split_path),
            "genotype_path": str(snp_root / "hybrid_snp_train.memmap"),
            "genotype_bytes": int(genotype.nbytes),
            "marker_index_path": str(snp_root / "snp_info.csv"),
            "train_records": len(train),
            "train_unique_genotypes": len(genotype_rows),
            "validation_records_in_manifest": int(task["validation_n"]),
            "external2022_records_in_manifest": int(task["test_n"]),
            "validation_records_used": 0,
            "external2022_records_used": 0,
            "training_environments": sorted(set(environments)),
            "phenotype_training_mean": mean,
            "phenotype_training_sd": scale,
            "n_markers": int(genotype.shape[1]),
        },
        train_source_row_ids=train["source_row_id"].to_numpy(dtype=str),
        train_hybrids=train["Hybrid"].to_numpy(dtype=str),
    )
