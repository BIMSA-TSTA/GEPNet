#!/usr/bin/env python3
"""Publish and audit the canonical FIP wheat 0/1/2 genotype matrix.

The source matrix is already directionally encoded by marker metadata.  This
script only converts IEEE NaN to the explicit integer sentinel -1; it never
infers alleles from population frequency and performs no imputation or QC.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE_DEFAULT = HERE / "server_ready/genotype_mapped_only/genotype_allele2_count.npz"
CATEGORY_DEFAULT = HERE / "server_ready/genotype_mapped_only/genotype_category_id_strict.npz"
SNP_INDEX_DEFAULT = HERE / "server_ready/genotype_mapped_only/snp_index.csv"
OUTPUT_DEFAULT = HERE / "server_ready/genotype_mapped_only/genotype_dosage_012.npz"
SUMMARY_DEFAULT = HERE / "server_ready/genotype_mapped_only/genotype_dosage_012_summary.json"
MISSING_SENTINEL = -1


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(HERE.parent.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def build(source: Path, category_path: Path, snp_index_path: Path) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(source, allow_pickle=False) as src:
        required = {"allele2_dosage", "material_ids", "marker_ids", "allele_1", "allele_2"}
        missing = sorted(required - set(src.files))
        if missing:
            raise ValueError(f"Source dosage lacks fields: {missing}")
        raw = src["allele2_dosage"].astype(np.float32, copy=False)
        material_ids = src["material_ids"].astype(str)
        marker_ids = src["marker_ids"].astype(str)
        allele_1 = src["allele_1"].astype(str)
        allele_2 = src["allele_2"].astype(str)

    finite = np.isfinite(raw)
    if not np.isin(raw[finite], np.asarray([0.0, 1.0, 2.0], dtype=np.float32)).all():
        raise ValueError("Finite authoritative dosage values are not all 0/1/2")
    dosage = np.full(raw.shape, MISSING_SENTINEL, dtype=np.int8)
    dosage[finite] = raw[finite].astype(np.int8)

    with np.load(category_path, allow_pickle=False) as strict:
        category = strict["category_id"]
        category_materials = strict["material_ids"].astype(str)
        category_markers = strict["marker_ids"].astype(str)
    if not np.array_equal(material_ids, category_materials):
        raise ValueError("Source dosage and strict category material order differ")
    if not np.array_equal(marker_ids, category_markers):
        raise ValueError("Source dosage and strict category marker order differ")
    unknown = category == 11
    if not np.array_equal(dosage == MISSING_SENTINEL, unknown):
        raise ValueError("Dosage missing cells and strict-category UNKNOWN cells differ")

    snp = pd.read_csv(snp_index_path)
    if not np.array_equal(snp["marker_id"].astype(str).to_numpy(), marker_ids):
        raise ValueError("SNP index and dosage marker order differ")
    if not np.array_equal(snp["allele_1"].astype(str).to_numpy(), allele_1):
        raise ValueError("SNP index and source allele_1 arrays differ")
    if not np.array_equal(snp["allele_2"].astype(str).to_numpy(), allele_2):
        raise ValueError("SNP index and source allele_2 arrays differ")

    reconstructed = dosage.astype(np.float32)
    reconstructed[dosage == MISSING_SENTINEL] = np.nan
    if not np.array_equal(raw, reconstructed, equal_nan=True):
        raise ValueError("Integer dosage cannot losslessly reconstruct authoritative source")

    counts = {str(value): int(np.count_nonzero(dosage == value)) for value in (-1, 0, 1, 2)}
    arrays = {
        "dosage_012": dosage,
        "material_ids": material_ids,
        "marker_ids": marker_ids,
        "allele_1": allele_1,
        "allele_2": allele_2,
        "missing_sentinel": np.asarray(MISSING_SENTINEL, dtype=np.int8),
    }
    summary = {
        "shape": list(dosage.shape),
        "dtype": str(dosage.dtype),
        "allowed_values": [-1, 0, 1, 2],
        "missing_sentinel": MISSING_SENTINEL,
        "value_counts": counts,
        "encoding": "allele_1/allele_1=0, heterozygote=1, allele_2/allele_2=2",
        "direction_rule": "fixed by marker allele order; never frequency-oriented",
        "imputation_performed": False,
        "standardization_performed": False,
        "formal_qc_deletion_performed": False,
        "source_float_nan_reconstruction_exact": True,
        "strict_category_material_order_identical": True,
        "strict_category_marker_order_identical": True,
        "strict_unknown_mask_identical_to_missing": True,
        "snp_index_marker_and_allele_order_identical": True,
        "source": portable_path(source),
        "source_sha256": sha256(source),
        "strict_category": portable_path(category_path),
        "strict_category_sha256": sha256(category_path),
        "snp_index": portable_path(snp_index_path),
        "snp_index_sha256": sha256(snp_index_path),
        "training_rule": "fit imputation/centering/scaling on unique training materials in each task only",
    }
    return arrays, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE_DEFAULT)
    parser.add_argument("--strict-category", type=Path, default=CATEGORY_DEFAULT)
    parser.add_argument("--snp-index", type=Path, default=SNP_INDEX_DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--summary", type=Path, default=SUMMARY_DEFAULT)
    parser.add_argument("--force", action="store_true", help="replace only the two derived dosage artifacts")
    args = parser.parse_args()
    for path in (args.output, args.summary):
        if path.exists() and not args.force:
            raise FileExistsError(f"Refusing to overwrite: {path}; pass --force for derived artifacts")
    arrays, summary = build(args.source, args.strict_category, args.snp_index)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    summary["output"] = portable_path(args.output)
    summary["output_sha256"] = sha256(args.output)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
