#!/usr/bin/env python3
"""Build the formal four-trait FIP wheat phenotype tables and spike audit."""

from __future__ import annotations

import argparse
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wheat_prep_common import (
    EXCLUDED_TRAIT_SPECS,
    TRAIT_SPECS,
    configure_logging,
    default_output_dir,
    ensure_output_dir,
    load_pickle_dataframe,
    require_files,
    resolve_sources,
    save_run_config,
    stable_sample_id,
    write_json,
)


FORMAL_TRAITS = ("yield", "height", "protein", "spike_count_final")
SCALAR_TRAITS = ("yield", "height", "protein")
BASE_SOURCE_COLUMNS = (
    "plot_uid",
    "genotype_id",
    "yearsite_uid",
    "harvest_year",
    "split",
)
REQUIRED_SOURCE_FIELDS = (
    "plot_uid",
    "genotype_id",
    "yearsite_uid",
    "harvest_year",
    "split",
    "yield_adjusted_value",
    "height_final_value",
    "protein_value",
    "spike_count_values",
    "spike_count_dates",
)
PLOT_LONG_COLUMNS = (
    "plot_uid",
    "material_id",
    "environment_id",
    "harvest_year",
    "original_split",
    "trait",
    "phenotype",
    "source_column",
    "unit",
    "trait_status",
    "selected_observation_date",
    "selected_observation_position",
    "raw_value_sequence_length",
    "raw_date_sequence_length",
    "valid_observation_count",
    "extraction_status",
    "source_plot_timepoint",
)


class SpikeSequenceLengthError(ValueError):
    """Raised for a values/dates length mismatch while retaining audit details."""

    def __init__(self, message: str, audit: dict[str, Any]) -> None:
        super().__init__(message)
        self.audit = audit


def _missing_sequence(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    return bool(isinstance(value, (float, np.floating)) and np.isnan(value))


def _sequence_or_none(value: Any) -> list[Any] | None:
    if _missing_sequence(value):
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"expected a sequence, received {type(value).__name__}")
    return list(value)


def _timestamp_text(value: pd.Timestamp) -> str:
    timestamp = pd.Timestamp(value)
    if (
        timestamp.hour == 0
        and timestamp.minute == 0
        and timestamp.second == 0
        and timestamp.microsecond == 0
        and timestamp.nanosecond == 0
    ):
        return timestamp.date().isoformat()
    return timestamp.isoformat()


def extract_spike_count_final(
    values: Any,
    dates: Any,
    *,
    plot_uid: str = "",
    raise_on_length_mismatch: bool = True,
) -> tuple[float | None, dict[str, Any]]:
    """Extract the value at the last valid date without positional truncation.

    Ties at the maximum date are resolved by taking the greatest zero-based
    original sequence position. A length mismatch is never repaired or zipped.
    """

    audit: dict[str, Any] = {
        "plot_uid": str(plot_uid),
        "source_column": "spike_count_values|spike_count_dates",
        "selected_final_date": "",
        "selected_original_position": pd.NA,
        "position_index_base": 0,
        "selected_value": np.nan,
        "raw_value_sequence_length": pd.NA,
        "raw_date_sequence_length": pd.NA,
        "valid_observation_count": 0,
        "maximum_date_valid_pair_count": 0,
        "maximum_date_tie": False,
        "extraction_status": "",
        "failure_reason": "",
    }
    try:
        value_sequence = _sequence_or_none(values)
        date_sequence = _sequence_or_none(dates)
    except TypeError as exc:
        audit["extraction_status"] = "error_invalid_sequence_type"
        audit["failure_reason"] = str(exc)
        return None, audit

    audit["raw_value_sequence_length"] = (
        pd.NA if value_sequence is None else len(value_sequence)
    )
    audit["raw_date_sequence_length"] = (
        pd.NA if date_sequence is None else len(date_sequence)
    )
    if value_sequence is None or date_sequence is None:
        audit["extraction_status"] = "unavailable_missing_sequence"
        audit["failure_reason"] = (
            "spike_count_values and/or spike_count_dates is missing"
        )
        return None, audit
    if len(value_sequence) != len(date_sequence):
        audit["extraction_status"] = "error_length_mismatch"
        audit["failure_reason"] = (
            f"values length {len(value_sequence)} != dates length {len(date_sequence)}"
        )
        error = SpikeSequenceLengthError(audit["failure_reason"], audit)
        if raise_on_length_mismatch:
            raise error
        return None, audit

    numeric_values = pd.to_numeric(
        pd.Series(value_sequence, dtype="object"), errors="coerce"
    ).to_numpy(dtype=float)
    parsed_dates = pd.to_datetime(
        pd.Series(date_sequence, dtype="object"), errors="coerce"
    )
    valid = np.isfinite(numeric_values) & parsed_dates.notna().to_numpy()
    valid_positions = np.flatnonzero(valid)
    audit["valid_observation_count"] = int(len(valid_positions))
    if not len(valid_positions):
        audit["extraction_status"] = "unavailable_no_valid_value_date_pair"
        audit["failure_reason"] = "no pair has both a finite value and a valid date"
        return None, audit

    maximum_date = parsed_dates.iloc[valid_positions].max()
    maximum_positions = [
        int(position)
        for position in valid_positions
        if parsed_dates.iloc[int(position)] == maximum_date
    ]
    selected_position = max(maximum_positions)
    selected_value = float(numeric_values[selected_position])
    audit.update(
        {
            "selected_final_date": _timestamp_text(pd.Timestamp(maximum_date)),
            "selected_original_position": selected_position,
            "selected_value": selected_value,
            "maximum_date_valid_pair_count": len(maximum_positions),
            "maximum_date_tie": len(maximum_positions) > 1,
            "extraction_status": "success",
            "failure_reason": "",
        }
    )
    return selected_value, audit


def extract_spike_count_table(
    phenotype: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the strict extractor to all plots and return usable rows + full audit."""

    plot_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for row in phenotype.itertuples(index=False):
        try:
            value, audit = extract_spike_count_final(
                getattr(row, "spike_count_values"),
                getattr(row, "spike_count_dates"),
                plot_uid=str(getattr(row, "plot_uid")),
                raise_on_length_mismatch=True,
            )
        except SpikeSequenceLengthError as exc:
            value, audit = None, exc.audit
        audit.update(
            {
                "material_id": str(getattr(row, "genotype_id")),
                "environment_id": str(getattr(row, "yearsite_uid")),
                "harvest_year": int(getattr(row, "harvest_year")),
                "original_split": str(getattr(row, "split")),
            }
        )
        audit_rows.append(audit)
        if value is None:
            continue
        position = int(audit["selected_original_position"])
        plot_rows.append(
            {
                "plot_uid": str(getattr(row, "plot_uid")),
                "material_id": str(getattr(row, "genotype_id")),
                "environment_id": str(getattr(row, "yearsite_uid")),
                "harvest_year": int(getattr(row, "harvest_year")),
                "original_split": str(getattr(row, "split")),
                "trait": "spike_count_final",
                "phenotype": float(value),
                "source_column": "spike_count_values|spike_count_dates",
                "unit": str(TRAIT_SPECS["spike_count_final"]["unit"]),
                "trait_status": str(
                    TRAIT_SPECS["spike_count_final"]["status"]
                ),
                "selected_observation_date": audit["selected_final_date"],
                "selected_observation_position": position,
                "raw_value_sequence_length": int(
                    audit["raw_value_sequence_length"]
                ),
                "raw_date_sequence_length": int(
                    audit["raw_date_sequence_length"]
                ),
                "valid_observation_count": int(
                    audit["valid_observation_count"]
                ),
                "extraction_status": "success",
                "source_plot_timepoint": (
                    f"{getattr(row, 'plot_uid')}@{audit['selected_final_date']}"
                    f"#{position}"
                ),
            }
        )
    plot = pd.DataFrame(plot_rows, columns=PLOT_LONG_COLUMNS)
    audit = pd.DataFrame(audit_rows)
    return plot, audit


def _scalar_plot_long(phenotype: pd.DataFrame, trait: str) -> pd.DataFrame:
    spec = TRAIT_SPECS[trait]
    source = str(spec["column"])
    current = phenotype.loc[:, [*BASE_SOURCE_COLUMNS, source]].copy()
    current["phenotype"] = pd.to_numeric(current[source], errors="coerce")
    finite = np.isfinite(current["phenotype"].to_numpy(dtype=float))
    current = current.loc[finite].rename(
        columns={
            "genotype_id": "material_id",
            "yearsite_uid": "environment_id",
            "split": "original_split",
        }
    )
    current["trait"] = trait
    current["source_column"] = source
    current["unit"] = spec["unit"]
    current["trait_status"] = spec["status"]
    current["selected_observation_date"] = ""
    current["selected_observation_position"] = pd.NA
    current["raw_value_sequence_length"] = pd.NA
    current["raw_date_sequence_length"] = pd.NA
    current["valid_observation_count"] = 1
    current["extraction_status"] = "direct_scalar_valid"
    current["source_plot_timepoint"] = ""
    return current.loc[:, PLOT_LONG_COLUMNS]


def build_plot_long(
    phenotype: pd.DataFrame,
    environment_metadata: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create usable plot-level records for exactly the four formal traits."""

    del environment_metadata  # Heading/DTH are intentionally excluded this round.
    missing = sorted(set(REQUIRED_SOURCE_FIELDS) - set(phenotype.columns))
    if missing:
        raise ValueError(f"Phenotype source misses required fields: {missing}")
    scalar = [_scalar_plot_long(phenotype, trait) for trait in SCALAR_TRAITS]
    spike, audit = extract_spike_count_table(phenotype)
    plot_long = pd.concat([*scalar, spike], ignore_index=True)
    plot_long["phenotype"] = pd.to_numeric(
        plot_long["phenotype"], errors="raise"
    )
    if not np.isfinite(plot_long["phenotype"].to_numpy(dtype=float)).all():
        raise ValueError("Usable plot-long phenotype contains NaN/Inf")
    return plot_long, audit


def _join_nonempty(values: pd.Series) -> str:
    return "|".join(
        sorted(
            str(value)
            for value in values
            if pd.notna(value) and str(value).strip()
        )
    )


def aggregate(plot_long: pd.DataFrame) -> pd.DataFrame:
    """Aggregate every trait identically by material x environment mean."""

    keys = ["trait", "material_id", "environment_id", "harvest_year"]
    trait_frames: list[pd.DataFrame] = []
    for trait in FORMAL_TRAITS:
        current = plot_long.loc[plot_long["trait"].eq(trait)].copy()
        if trait in SCALAR_TRAITS:
            # Preserve the float16-source representation used by the frozen
            # yield/height splits. Concatenating spike float64 values would
            # otherwise change legacy CSV bytes without changing the science.
            current["phenotype"] = current["phenotype"].astype(np.float16)
        grouped = current.groupby(keys, sort=True, dropna=False)
        aggregated = grouped.agg(
            phenotype=("phenotype", "mean"),
            phenotype_std=("phenotype", "std"),
            phenotype_min=("phenotype", "min"),
            phenotype_max=("phenotype", "max"),
            n_replicates=("phenotype", "size"),
            source_column=("source_column", "first"),
            unit=("unit", "first"),
            trait_status=("trait_status", "first"),
            source_plot_uids=(
                "plot_uid", lambda values: "|".join(sorted(map(str, values)))
            ),
            original_splits=(
                "original_split",
                lambda values: "|".join(sorted(set(map(str, values)))),
            ),
            selected_observation_dates=("selected_observation_date", _join_nonempty),
            selected_observation_positions=(
                "selected_observation_position",
                _join_nonempty,
            ),
            source_plot_timepoints=("source_plot_timepoint", _join_nonempty),
        ).reset_index()
        if trait in SCALAR_TRAITS:
            numeric_columns = [
                "phenotype",
                "phenotype_std",
                "phenotype_min",
                "phenotype_max",
            ]
            rendered = aggregated[numeric_columns].to_csv(
                index=False, lineterminator="\n"
            )
            parsed_numeric = pd.read_csv(io.StringIO(rendered))
            for column in numeric_columns:
                aggregated[column] = parsed_numeric[column].astype(float)
        trait_frames.append(aggregated)
    master = pd.concat(trait_frames, ignore_index=True)
    master["sample_id"] = [
        stable_sample_id(trait, material, environment)
        for trait, material, environment in master[
            ["trait", "material_id", "environment_id"]
        ].itertuples(index=False, name=None)
    ]
    master["aggregation"] = "mean_of_valid_plot_level_values"
    master["family_id"] = ""
    master["location"] = ""
    master["year"] = master["harvest_year"]
    columns = [
        "sample_id",
        "material_id",
        "environment_id",
        "trait",
        "phenotype",
        "n_replicates",
        "phenotype_std",
        "phenotype_min",
        "phenotype_max",
        "year",
        "harvest_year",
        "location",
        "family_id",
        "source_column",
        "unit",
        "trait_status",
        "aggregation",
        "source_plot_uids",
        "original_splits",
        "selected_observation_dates",
        "selected_observation_positions",
        "source_plot_timepoints",
    ]
    master = master.loc[:, columns].sort_values(
        ["trait", "environment_id", "material_id"]
    ).reset_index(drop=True)
    if master["sample_id"].duplicated().any():
        raise ValueError("Aggregated sample_id is not unique")
    return master


def source_inventory(path: Path, phenotype: pd.DataFrame) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size_bytes": int(path.stat().st_size),
        "table_rows": int(phenotype.shape[0]),
        "table_columns": int(phenotype.shape[1]),
        "columns": [str(column) for column in phenotype.columns],
        "required_field_presence": {
            field: field in phenotype.columns for field in REQUIRED_SOURCE_FIELDS
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fip-root", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--phenotype-pkl", type=Path)
    parser.add_argument("--environment-metadata-csv", type=Path)
    parser.add_argument("--material-id-mapping-csv", type=Path)
    parser.add_argument("--environment-features-csv", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=default_output_dir() / "server_ready"
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = configure_logging(args.verbose)
    sources = resolve_sources(args.fip_root, args.data_dir)
    phenotype_path = (args.phenotype_pkl or sources.phenotype_pkl).resolve()
    output = ensure_output_dir(args.output_dir)
    material_mapping_path = (
        args.material_id_mapping_csv
        or default_output_dir() / "material_id_mapping.csv"
    ).resolve()
    environment_features_path = (
        args.environment_features_csv or output / "environment_features_raw.csv"
    ).resolve()
    require_files(
        [
            phenotype_path,
            material_mapping_path,
            environment_features_path,
            sources.genotype_csv,
        ]
    )
    phenotype_unfiltered = load_pickle_dataframe(phenotype_path)
    inventory = source_inventory(phenotype_path, phenotype_unfiltered)
    missing_source = [
        field
        for field, present in inventory["required_field_presence"].items()
        if not present
    ]
    if missing_source:
        raise ValueError(f"Phenotype source misses required fields: {missing_source}")

    mapping = pd.read_csv(material_mapping_path, dtype=str, keep_default_na=False)
    mapping_required = {
        "original_id",
        "in_genotype",
        "in_phenotype",
        "exact_match",
    }
    if not mapping_required.issubset(mapping.columns):
        raise ValueError(
            f"Material mapping misses {sorted(mapping_required - set(mapping.columns))}"
        )
    high_confidence = (
        mapping["in_genotype"].str.lower().eq("true")
        & mapping["in_phenotype"].str.lower().eq("true")
        & mapping["exact_match"].str.lower().eq("true")
    )
    genotype_materials = set(mapping.loc[high_confidence, "original_id"].astype(str))
    if len(genotype_materials) != 308:
        raise ValueError(
            f"Formal high-confidence public-SNP material count must be 308, got "
            f"{len(genotype_materials)}"
        )
    phenotype = phenotype_unfiltered.loc[
        phenotype_unfiltered["genotype_id"].astype(str).isin(genotype_materials)
    ].copy()
    if phenotype["plot_uid"].astype(str).duplicated().any():
        raise ValueError("Filtered phenotype source duplicates plot_uid")
    if set(phenotype["genotype_id"].astype(str)) != genotype_materials:
        raise ValueError("Some mapped public-SNP materials have no phenotype rows")

    environment_metadata = None
    if args.environment_metadata_csv:
        require_files([args.environment_metadata_csv])
        environment_metadata = pd.read_csv(args.environment_metadata_csv, dtype=str)
    plot_long, spike_audit = build_plot_long(phenotype, environment_metadata)
    master = aggregate(plot_long)

    environment_features = pd.read_csv(environment_features_path, dtype=str)
    feature_environments = set(environment_features["environment_id"].astype(str))
    unmatched_materials = sorted(
        set(master["material_id"].astype(str)) - genotype_materials
    )
    unmatched_environments = sorted(
        set(master["environment_id"].astype(str)) - feature_environments
    )
    genotype_columns = set(
        pd.read_csv(sources.genotype_csv, nrows=0).columns.astype(str)[1:]
    )
    snp_columns_in_master = sorted(set(master.columns) & genotype_columns)
    validation = {
        "sample_id_unique": bool(master["sample_id"].is_unique),
        "duplicate_material_environment_trait_rows": int(
            master.duplicated(["material_id", "environment_id", "trait"]).sum()
        ),
        "missing_phenotype_rows": int(master["phenotype"].isna().sum()),
        "unmatched_material_ids": unmatched_materials,
        "unmatched_environment_ids": unmatched_environments,
        "snp_columns_in_master": snp_columns_in_master,
        "formal_material_count": len(genotype_materials),
        "source_rows_removed_for_missing_public_snp": int(
            len(phenotype_unfiltered) - len(phenotype)
        ),
        "original_split_trace_column": "original_splits",
        "original_split_used_for_new_partitioning": False,
        "all_trait_aggregation": "mean of finite plot-level values",
        "global_phenotype_imputation": False,
    }
    failures = [
        name
        for name, failed in {
            "sample_id_not_unique": not validation["sample_id_unique"],
            "duplicate_material_environment_trait": validation[
                "duplicate_material_environment_trait_rows"
            ]
            > 0,
            "missing_phenotype": validation["missing_phenotype_rows"] > 0,
            "unmatched_material": bool(unmatched_materials),
            "unmatched_environment": bool(unmatched_environments),
            "snp_matrix_expanded_into_master": bool(snp_columns_in_master),
        }.items()
        if failed
    ]
    if failures:
        raise ValueError(f"Master-table validation failed: {failures}")

    plot_long.to_csv(output / "phenotype_plot_long.csv", index=False, lineterminator="\n")
    master.to_csv(output / "training_master_long.csv", index=False, lineterminator="\n")
    for trait in FORMAL_TRAITS:
        group = master.loc[master["trait"].eq(trait)]
        if group.empty:
            raise ValueError(f"Formal trait {trait} has no aggregated records")
        group.to_csv(
            output / f"training_master_{trait}.csv",
            index=False,
            lineterminator="\n",
        )
    spike_audit.to_csv(
        output / "spike_count_final_extraction_audit.csv",
        index=False,
        lineterminator="\n",
    )

    trait_summary: dict[str, Any] = {}
    source_plot_count = len(phenotype)
    for trait in FORMAL_TRAITS:
        plot_group = plot_long.loc[plot_long["trait"].eq(trait)]
        master_group = master.loc[master["trait"].eq(trait)]
        trait_summary[trait] = {
            "source_column": (
                "spike_count_values|spike_count_dates"
                if trait == "spike_count_final"
                else TRAIT_SPECS[trait]["column"]
            ),
            "plot_records": int(len(plot_group)),
            "unavailable_plot_records": int(source_plot_count - len(plot_group)),
            "plot_missing_rate": float(1.0 - len(plot_group) / source_plot_count),
            "aggregated_records": int(len(master_group)),
            "materials": int(master_group["material_id"].nunique()),
            "environments": int(master_group["environment_id"].nunique()),
            "records_by_environment": {
                str(key): int(value)
                for key, value in master_group["environment_id"]
                .value_counts()
                .sort_index()
                .items()
            },
        }
    spike_status = {
        str(key): int(value)
        for key, value in spike_audit["extraction_status"]
        .value_counts(dropna=False)
        .sort_index()
        .items()
    }
    summary = {
        "source": inventory,
        "material_mapping": {
            "path": str(material_mapping_path),
            "size_bytes": int(material_mapping_path.stat().st_size),
            "table_rows": int(mapping.shape[0]),
            "table_columns": int(mapping.shape[1]),
            "formal_high_confidence_public_snp_materials": len(genotype_materials),
        },
        "environment_features": {
            "path": str(environment_features_path),
            "size_bytes": int(environment_features_path.stat().st_size),
            "table_rows": int(environment_features.shape[0]),
            "table_columns": int(environment_features.shape[1]),
        },
        "filtered_source_plot_rows": len(phenotype),
        "plot_long_rows": len(plot_long),
        "material_environment_trait_rows": len(master),
        "traits": trait_summary,
        "spike_extraction_status_counts": spike_status,
        "spike_length_mismatch_count": int(
            spike_audit["extraction_status"].eq("error_length_mismatch").sum()
        ),
        "spike_maximum_date_tie_count": int(
            spike_audit["maximum_date_tie"].fillna(False).astype(bool).sum()
        ),
        "spike_tie_rule": (
            "maximum valid date; if repeated, greatest zero-based original position"
        ),
        "excluded_fields": {
            key: value for key, value in EXCLUDED_TRAIT_SPECS.items()
        },
        "heading_exclusion": (
            "heading_value, heading_gdd, and heading_date are excluded from the "
            "formal comparison because the numerical unit is not independently confirmed"
        ),
        "snp_join_rule": "master keeps only mapped material_id; SNP rows remain separate",
        "validation": validation,
    }
    write_json(output / "master_table_summary.json", summary)
    write_json(output / "phenotype_source_inventory.json", inventory)
    dictionary = """# Server-ready four-trait data dictionary

- `phenotype_plot_long.csv`: usable plot-level records for yield, height, protein and spike_count_final.
- `training_master_long.csv`: material-by-environment means for exactly those four formal traits.
- `training_master_<trait>.csv`: one formal trait per file.
- `spike_count_final_extraction_audit.csv`: one row per source plot, including failures.
- `spike_count_final`: finite spike value paired with the maximum valid date; repeated maximum dates use the last original zero-based position.
- `n_replicates`, `phenotype_std`, `phenotype_min`, `phenotype_max`: plot-replicate audit fields.
- `source_plot_uids`, `original_splits`, `source_plot_timepoints`: provenance only.
- Original source split labels are not used for M1/ENV/G_AND_E partitioning.
- All traits use the mean of valid plot observations; missing phenotype is never imputed.
- heading_value, heading_gdd and heading_date remain in the source but are excluded because their numerical unit is not independently confirmed.
- Exactly the 308 high-confidence materials with public SNP rows enter formal tables.

Original Parquet/PKL files are read-only and are never overwritten.
"""
    (output / "data_dictionary.md").write_text(dictionary, encoding="utf-8")
    save_run_config(default_output_dir(), Path(__file__).name, vars(args), sources)
    logger.info(
        "Wrote %d plot-long rows, %d aggregate rows and %d spike audit rows",
        len(plot_long),
        len(master),
        len(spike_audit),
    )


if __name__ == "__main__":
    main()
