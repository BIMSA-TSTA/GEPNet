#!/usr/bin/env python3
"""Encode declared-allele diplotypes without imputation, scaling or QC deletion."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from wheat_prep_common import (
    MISSING_TOKENS,
    configure_logging,
    default_output_dir,
    ensure_output_dir,
    require_files,
    resolve_sources,
    save_run_config,
    write_json,
)


def safe_unicode(values: list[str] | np.ndarray) -> np.ndarray:
    text = [str(value) for value in values]
    width = max((len(value) for value in text), default=1)
    return np.asarray(text, dtype=f"U{width}")


def read_matrix(
    genotype_csv: Path, marker: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    allele_1 = marker["allele_1"].astype(str).str.strip().str.upper().to_numpy()
    allele_2 = marker["allele_2"].astype(str).str.strip().str.upper().to_numpy()
    n_markers = len(marker)
    rows: list[np.ndarray] = []
    material_ids: list[str] = []
    status_rows: list[np.ndarray] = []
    with genotype_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        marker_ids = [value.strip() for value in header[1:]]
        if len(marker_ids) != n_markers:
            raise ValueError("Genotype and marker-map column counts differ")
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(f"Malformed genotype row {line_number}")
            material_ids.append(row[0].strip())
            dosage = np.full(n_markers, np.nan, dtype=np.float32)
            # 0=valid call, 1=explicit missing token, 2=invalid/outside declared pair.
            call_status = np.zeros(n_markers, dtype=np.uint8)
            for index, raw in enumerate(row[1:]):
                value = raw.strip().upper()
                if value in MISSING_TOKENS:
                    call_status[index] = 1
                    continue
                a1, a2 = allele_1[index], allele_2[index]
                if (
                    len(value) == 2
                    and len(a1) == 1
                    and len(a2) == 1
                    and a1 != a2
                    and all(base in {a1, a2} for base in value)
                ):
                    dosage[index] = float(value.count(a2))
                else:
                    call_status[index] = 2
            rows.append(dosage)
            status_rows.append(call_status)
    return np.stack(rows), np.stack(status_rows), material_ids, marker_ids


def load_train_ids(path: Path | None, column: str) -> set[str] | None:
    if path is None:
        return None
    frame = pd.read_csv(path, dtype=str)
    if column not in frame.columns:
        raise ValueError(f"{path} does not contain {column!r}")
    return set(frame[column].dropna().astype(str))


def compute_qc(matrix: np.ndarray, row_indices: np.ndarray) -> dict[str, np.ndarray]:
    train = matrix[row_indices]
    missing = np.isnan(train)
    observed = ~missing
    observed_count = observed.sum(axis=0)
    allele2_sum = np.where(observed, train, 0.0).sum(axis=0)
    allele2_frequency = np.divide(
        allele2_sum,
        2.0 * observed_count,
        out=np.full(matrix.shape[1], np.nan),
        where=observed_count > 0,
    )
    maf = np.minimum(allele2_frequency, 1.0 - allele2_frequency)
    return {
        "missing_rate": missing.mean(axis=0),
        "observed_count": observed_count,
        "allele2_frequency": allele2_frequency,
        "maf": maf,
        "sample_missing_rate": missing.mean(axis=1),
    }


def qc_threshold_preview(qc: dict[str, np.ndarray]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for max_missing in (0.05, 0.10, 0.20):
        for min_maf in (0.01, 0.05, 0.10):
            keep = (
                (qc["missing_rate"] <= max_missing)
                & np.isfinite(qc["maf"])
                & (qc["maf"] >= min_maf)
            )
            counts[f"max_missing_{max_missing:.2f}_min_maf_{min_maf:.2f}"] = int(
                keep.sum()
            )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fip-root", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--snp-scope", choices=("mapped-only", "all"), default="mapped-only"
    )
    parser.add_argument("--train-materials-csv", type=Path)
    parser.add_argument("--train-material-id-column", default="material_id")
    parser.add_argument("--max-snp-missing", type=float, default=0.20)
    parser.add_argument("--max-sample-missing", type=float, default=0.10)
    parser.add_argument("--min-maf", type=float, default=0.05)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logger = configure_logging(args.verbose)
    for value, name in (
        (args.max_snp_missing, "max-snp-missing"),
        (args.max_sample_missing, "max-sample-missing"),
        (args.min_maf, "min-maf"),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f"--{name} must be in [0, 1]")
    sources = resolve_sources(args.fip_root, args.data_dir)
    require_files([sources.genotype_csv, sources.marker_csv])
    default_version = (
        "genotype_mapped_only" if args.snp_scope == "mapped-only" else "genotype_all_snps"
    )
    output = ensure_output_dir(
        args.output_dir or default_output_dir() / "server_ready" / default_version
    )
    marker = pd.read_csv(sources.marker_csv, dtype=str, keep_default_na=False)
    full_matrix, full_status, material_ids, full_marker_ids = read_matrix(
        sources.genotype_csv, marker
    )
    if full_marker_ids != marker["marker_id"].astype(str).tolist():
        raise ValueError("Genotype SNP order does not exactly match marker map")
    full_positions = pd.to_numeric(marker["start"], errors="coerce").to_numpy(float)
    full_ends = pd.to_numeric(marker["end"], errors="coerce").to_numpy(float)
    chrom_text = marker["chrom"].astype(str).str.strip()
    reliable_position = np.isfinite(full_positions) & ~chrom_text.str.upper().isin(
        {"", "NA", "NAN", "NONE"}
    ).to_numpy()
    scope_mask = (
        reliable_position
        if args.snp_scope == "mapped-only"
        else np.ones(len(marker), dtype=bool)
    )
    original_indices = np.flatnonzero(scope_mask)
    selected_marker = marker.loc[scope_mask].reset_index(drop=True).copy()
    matrix = full_matrix[:, scope_mask].astype(np.float32, copy=False)
    call_status = full_status[:, scope_mask]
    marker_ids = [full_marker_ids[index] for index in original_indices]
    positions = full_positions[scope_mask]
    ends = full_ends[scope_mask]
    selected_position_available = reliable_position[scope_mask]
    if marker_ids != selected_marker["marker_id"].astype(str).tolist():
        raise ValueError("Selected SNP order changed relative to the marker map")
    train_ids = load_train_ids(args.train_materials_csv, args.train_material_id_column)
    if train_ids is None:
        row_indices = np.arange(len(material_ids))
        scope = "all_materials_descriptive_preview_not_for_final_training"
    else:
        row_indices = np.asarray(
            [index for index, value in enumerate(material_ids) if value in train_ids],
            dtype=np.int64,
        )
        absent = train_ids - set(material_ids)
        if absent:
            raise ValueError(f"{len(absent)} training material IDs lack genotype rows")
        if row_indices.size == 0:
            raise ValueError("No training material IDs matched")
        scope = "training_materials_only"
    qc = compute_qc(matrix, row_indices)
    marker_keep = (
        (qc["missing_rate"] <= args.max_snp_missing)
        & np.isfinite(qc["maf"])
        & (qc["maf"] >= args.min_maf)
    )
    sample_missing_all = np.isnan(matrix).mean(axis=1)
    sample_keep = sample_missing_all <= args.max_sample_missing
    chromosome_block = selected_marker["chrom"].astype(str).to_numpy(copy=True)
    chromosome_block[~selected_position_available] = "unplaced"
    placement_status = np.where(selected_position_available, "mapped", "unplaced")
    np.savez_compressed(
        output / "genotype_allele2_count.npz",
        allele2_dosage=matrix,
        material_ids=safe_unicode(material_ids),
        marker_ids=safe_unicode(marker_ids),
        allele_1=safe_unicode(selected_marker["allele_1"].tolist()),
        allele_2=safe_unicode(selected_marker["allele_2"].tolist()),
        chromosome=safe_unicode(selected_marker["chrom"].tolist()),
        chromosome_block=safe_unicode(chromosome_block),
        position=positions,
        end_position=ends,
        placement_status=safe_unicode(placement_status),
        original_snp_column_index=original_indices.astype(np.int64),
        qc_preview_keep_mask=marker_keep.astype(bool),
        qc_scope=np.asarray(scope, dtype="U64"),
    )
    material_index = pd.DataFrame(
        {
            "material_row_index": np.arange(len(material_ids)),
            "material_id": material_ids,
            "dosage_0_count": (matrix == 0).sum(axis=1),
            "dosage_1_count": (matrix == 1).sum(axis=1),
            "dosage_2_count": (matrix == 2).sum(axis=1),
            "effective_missing_count": np.isnan(matrix).sum(axis=1),
            "effective_missing_rate": sample_missing_all,
            "explicit_missing_count": (call_status == 1).sum(axis=1),
            "out_of_declared_allele_pair_count": (call_status == 2).sum(axis=1),
            "preview_sample_keep": sample_keep,
        }
    )
    snp_index = selected_marker.copy()
    snp_index.insert(0, "snp_column_index", np.arange(len(selected_marker)))
    snp_index["original_snp_column_index"] = original_indices
    snp_index["placement_status"] = placement_status
    snp_index["chromosome_block"] = chromosome_block
    snp_index["qc_scope"] = scope
    snp_index["qc_missing_rate"] = qc["missing_rate"]
    snp_index["qc_allele2_frequency"] = qc["allele2_frequency"]
    snp_index["qc_maf"] = qc["maf"]
    snp_index["qc_keep"] = marker_keep
    snp_index["position_available"] = selected_position_available
    dosage_counts = {
        "dosage_0": (matrix == 0).sum(axis=0),
        "dosage_1": (matrix == 1).sum(axis=0),
        "dosage_2": (matrix == 2).sum(axis=0),
        "nan": np.isnan(matrix).sum(axis=0),
    }
    for name, values in dosage_counts.items():
        snp_index[f"{name}_count"] = values
    observed_state_count = sum((matrix == value).any(axis=0) for value in (0, 1, 2))
    snp_index["observed_dosage_state_count"] = observed_state_count
    snp_index["monomorphic_all_materials_preview"] = observed_state_count <= 1
    material_index.to_csv(output / "material_id_index.csv", index=False)
    snp_index.to_csv(output / "snp_index.csv", index=False)
    qc_columns = [
        "snp_column_index",
        "original_snp_column_index",
        "marker_id",
        "chrom",
        "start",
        "placement_status",
        "qc_scope",
        "qc_missing_rate",
        "qc_allele2_frequency",
        "qc_maf",
        "qc_keep",
        "dosage_0_count",
        "dosage_1_count",
        "dosage_2_count",
        "nan_count",
        "observed_dosage_state_count",
        "monomorphic_all_materials_preview",
    ]
    snp_index[qc_columns].to_csv(output / "genotype_qc_preview.csv", index=False)
    total_cells = int(matrix.size)
    call_counts = {
        "dosage_0": int((matrix == 0).sum()),
        "dosage_1": int((matrix == 1).sum()),
        "dosage_2": int((matrix == 2).sum()),
        "nan": int(np.isnan(matrix).sum()),
        "explicit_missing_to_nan": int((call_status == 1).sum()),
        "invalid_or_out_of_pair_to_nan": int((call_status == 2).sum()),
    }
    summary = {
        "source_genotype": str(sources.genotype_csv),
        "source_marker_map": str(sources.marker_csv),
        "matrix_shape": list(matrix.shape),
        "matrix_dtype": str(matrix.dtype),
        "snp_scope": args.snp_scope,
        "source_snp_count": int(len(marker)),
        "mapped_snp_count_in_source": int(reliable_position.sum()),
        "selected_mapped_snp_count": int(selected_position_available.sum()),
        "selected_unplaced_snp_count": int((~selected_position_available).sum()),
        "call_counts": call_counts,
        "total_cells": total_cells,
        "nan_representation": "IEEE NaN in float32; no imputation performed",
        "stable_intermediate_encoding": (
            "marker allele_1 homozygote=0, heterozygote=1, marker allele_2 "
            "homozygote=2; explicit missing and invalid/out-of-pair calls=NaN"
        ),
        "encoding_direction_rule": (
            "Fixed by marker metadata allele order; never reoriented by all-material or fold frequency"
        ),
        "qc_scope": scope,
        "qc_training_material_count": int(row_indices.size),
        "qc_thresholds": {
            "max_snp_missing": args.max_snp_missing,
            "max_sample_missing": args.max_sample_missing,
            "min_maf": args.min_maf,
        },
        "qc_snps_kept": int(marker_keep.sum()),
        "qc_snps_total": int(marker_keep.size),
        "monomorphic_snps_all_materials_preview": int(
            (observed_state_count <= 1).sum()
        ),
        "qc_threshold_preview_counts": qc_threshold_preview(qc),
        "preview_samples_kept": int(sample_keep.sum()),
        "snp_order_matches_selected_marker_rows": True,
        "material_order_matches_source_rows": True,
        "all_invalid_calls_are_nan": bool(
            np.isnan(matrix[call_status == 2]).all()
        ),
        "all_explicit_missing_calls_are_nan": bool(
            np.isnan(matrix[call_status == 1]).all()
        ),
        "formal_qc_deletion_performed": False,
        "imputation_performed": False,
        "standardization_performed": False,
        "training_rule": (
            "Keep this fixed marker-declared encoding. For every CV task, fit any optional "
            "QC decision, NaN imputation, centering and scaling on training materials only."
        ),
    }
    write_json(output / "genotype_encoding_summary.json", summary)
    dictionary = f"""# Genotype data dictionary

- Version: `{args.snp_scope}`.
- `genotype_allele2_count.npz`: float32 material x SNP matrix in `allele2_dosage` with shape {matrix.shape[0]} x {matrix.shape[1]}.
- Encoding: marker `allele_1/allele_1` = 0, heterozygote = 1, marker `allele_2/allele_2` = 2.
- Missing/invalid calls: IEEE NaN; no imputation, centering or standardization was performed.
- `material_id_index.csv`: immutable source material row order and per-material call counts.
- `snp_index.csv`: selected SNP order, original column index, declared alleles, map fields and placement status.
- `genotype_qc_preview.csv`: descriptive all-material or explicitly supplied training-material QC only; no SNP was removed by MAF/missingness.
- Unplaced SNPs: {int((~selected_position_available).sum())}; their placement is labelled `unplaced` without fabricated chromosome or position.

Formal fold preprocessing must fit imputation and scaling on training materials only and apply the saved parameters to validation/test.
"""
    (output / "data_dictionary.md").write_text(dictionary, encoding="utf-8")
    save_run_config(output, Path(__file__).name, vars(args), sources)
    logger.info("Wrote numeric intermediate %s", output / "genotype_allele2_count.npz")


if __name__ == "__main__":
    main()
