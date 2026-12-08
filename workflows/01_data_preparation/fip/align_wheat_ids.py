#!/usr/bin/env python3
"""Exact-only alignment of FIP1 material IDs and SNP IDs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from wheat_prep_common import (
    configure_logging,
    default_output_dir,
    ensure_output_dir,
    load_pickle_dataframe,
    normalize_exact_identifier,
    require_files,
    resolve_sources,
    save_run_config,
)


def read_genotype_axes(path: Path) -> tuple[str, list[str], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        materials = [row[0] for row in reader if row]
    return header[0], materials, header[1:]


def build_material_mapping(
    genotype_ids: list[str], phenotype_ids: list[str]
) -> pd.DataFrame:
    genotype_set = set(genotype_ids)
    phenotype_set = set(phenotype_ids)
    records = []
    for original in sorted(genotype_set | phenotype_set):
        normalized, rule = normalize_exact_identifier(original)
        records.append(
            {
                "original_id": original,
                "normalized_id": normalized,
                "normalization_rule": rule,
                "in_genotype": original in genotype_set,
                "in_phenotype": original in phenotype_set,
                "exact_match": original in genotype_set and original in phenotype_set,
            }
        )
    return pd.DataFrame(records)


def build_snp_mapping(genotype_snps: list[str], marker: pd.DataFrame) -> pd.DataFrame:
    marker_ids = marker["marker_id"].astype(str).tolist()
    genotype_index = {value: index for index, value in enumerate(genotype_snps)}
    map_index = {value: index for index, value in enumerate(marker_ids)}
    records = []
    marker_lookup = marker.set_index("marker_id", drop=False)
    for original in sorted(set(genotype_snps) | set(marker_ids)):
        normalized, rule = normalize_exact_identifier(original)
        map_record = marker_lookup.loc[original] if original in marker_lookup.index else None
        records.append(
            {
                "original_id": original,
                "normalized_id": normalized,
                "normalization_rule": rule,
                "genotype_column_index": genotype_index.get(original, ""),
                "map_row_index": map_index.get(original, ""),
                "in_genotype": original in genotype_index,
                "in_marker_map": original in map_index,
                "exact_match": original in genotype_index and original in map_index,
                "chrom": "" if map_record is None else map_record.get("chrom", ""),
                "start": "" if map_record is None else map_record.get("start", ""),
                "end": "" if map_record is None else map_record.get("end", ""),
                "allele_1": "" if map_record is None else map_record.get("allele_1", ""),
                "allele_2": "" if map_record is None else map_record.get("allele_2", ""),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fip-root", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logger = configure_logging(args.verbose)
    sources = resolve_sources(args.fip_root, args.data_dir)
    require_files([sources.genotype_csv, sources.marker_csv, sources.phenotype_pkl])
    output = ensure_output_dir(args.output_dir)
    first_column, genotype_ids, genotype_snps = read_genotype_axes(sources.genotype_csv)
    phenotype = load_pickle_dataframe(sources.phenotype_pkl)
    phenotype_ids = phenotype["genotype_id"].astype(str).tolist()
    marker = pd.read_csv(sources.marker_csv, dtype=str, keep_default_na=False)
    material_mapping = build_material_mapping(genotype_ids, phenotype_ids)
    snp_mapping = build_snp_mapping(genotype_snps, marker)
    material_mapping.to_csv(output / "material_id_mapping.csv", index=False)
    snp_mapping.to_csv(output / "snp_id_mapping.csv", index=False)
    genotype_set = set(genotype_ids)
    phenotype_set = set(phenotype_ids)
    marker_set = set(marker["marker_id"].astype(str))
    missing_position = int(
        marker["start"].astype(str).str.strip().isin({"", "NA", "NaN", "nan"}).sum()
    )
    non_identity_material_ids = int(
        material_mapping["normalization_rule"].ne("identity").sum()
    )
    report = f"""# Wheat ID alignment report

- Genotype first column: `{first_column}`
- Genotype materials: **{len(genotype_set)}**
- Phenotype materials: **{len(phenotype_set)}**
- Exact material intersection: **{len(genotype_set & phenotype_set)}**
- Genotype-only materials: **{len(genotype_set - phenotype_set)}**
- Phenotype-only materials: **{len(phenotype_set - genotype_set)}**
- Duplicate genotype material IDs: **{len(genotype_ids) - len(genotype_set)}**
- Material IDs requiring normalization: **{non_identity_material_ids}**
- Genotype SNP IDs: **{len(genotype_snps)}**
- Marker-map SNP IDs: **{len(marker_set)}**
- Exact SNP intersection: **{len(set(genotype_snps) & marker_set)}**
- SNPs without map: **{len(set(genotype_snps) - marker_set)}**
- Map rows without genotype column: **{len(marker_set - set(genotype_snps))}**
- SNP order equals map order: **{genotype_snps == marker['marker_id'].astype(str).tolist()}**
- SNPs lacking a physical position: **{missing_position}** (flagged in the mapping; not deleted)

No fuzzy matching is applied. `normalized_id` uses identity unless surrounding whitespace
exists; all original IDs remain available in the mapping files.
"""
    (output / "id_alignment_report.md").write_text(report, encoding="utf-8")
    save_run_config(output, Path(__file__).name, vars(args), sources)
    logger.info("Material intersection: %d", len(genotype_set & phenotype_set))


if __name__ == "__main__":
    main()
