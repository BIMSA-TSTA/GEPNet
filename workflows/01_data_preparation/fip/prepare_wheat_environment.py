#!/usr/bin/env python3
"""Aggregate full-growing-year hourly FIP1 weather into fixed numeric features."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from wheat_prep_common import (
    configure_logging,
    default_output_dir,
    ensure_output_dir,
    load_pickle_dataframe,
    require_files,
    resolve_sources,
    save_run_config,
    write_json,
)


def summarize_array(values: object) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    if not finite.any():
        return {
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "p10": np.nan,
            "median": np.nan,
            "p90": np.nan,
            "max": np.nan,
            "missing_rate": 1.0,
        }
    valid = array[finite]
    return {
        "mean": float(valid.mean()),
        "std": float(valid.std(ddof=0)),
        "min": float(valid.min()),
        "p10": float(np.quantile(valid, 0.10)),
        "median": float(np.quantile(valid, 0.50)),
        "p90": float(np.quantile(valid, 0.90)),
        "max": float(valid.max()),
        "missing_rate": float((~finite).mean()),
    }


def make_features(
    frame: pd.DataFrame, base_temperature: float, heat_threshold: float
) -> tuple[pd.DataFrame, dict[str, object]]:
    value_columns = [column for column in frame.columns if column.endswith("_values")]
    records: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        record: dict[str, object] = {
            "environment_id": str(row["yearsite_uid"]),
            "harvest_year": int(row["harvest_year"]),
        }
        for column in value_columns:
            prefix = column[: -len("_values")]
            for statistic, value in summarize_array(row[column]).items():
                record[f"{prefix}__{statistic}"] = value
        dates = pd.to_datetime(
            np.asarray(row["temperature_air_200cm_dates"]), errors="coerce"
        )
        record["season_start"] = str(dates.min().date())
        record["season_end"] = str(dates.max().date())
        record["season_days"] = int(pd.Series(dates).nunique())
        air = np.asarray(row["temperature_air_200cm_values"], dtype=float)
        finite_air = air[np.isfinite(air)]
        record["temperature_air_200cm__frost_hours"] = int((finite_air < 0).sum())
        record["temperature_air_200cm__heat_hours"] = int(
            (finite_air > heat_threshold).sum()
        )
        daily = pd.DataFrame({"date": dates, "air": air}).groupby("date")["air"].mean()
        record["temperature_air_200cm__gdd_sum"] = float(
            np.maximum(daily.to_numpy(float) - base_temperature, 0.0).sum()
        )
        precipitation = np.asarray(row["precipitation_200cm_values"], dtype=float)
        valid_precip = precipitation[np.isfinite(precipitation)]
        record["precipitation_200cm__sum"] = float(valid_precip.sum())
        record["precipitation_200cm__wet_hours"] = int((valid_precip > 0).sum())
        irradiance = np.asarray(row["irradiance_solar_200cm_values"], dtype=float)
        valid_irradiance = irradiance[np.isfinite(irradiance)]
        record["irradiance_solar_200cm__sum"] = float(valid_irradiance.sum())
        records.append(record)
    features = pd.DataFrame(records)
    metadata_columns = {"environment_id", "season_start", "season_end"}
    numeric_columns = [
        column
        for column in features.columns
        if column not in metadata_columns and pd.api.types.is_numeric_dtype(features[column])
    ]
    signatures = []
    for _, row in features[numeric_columns].iterrows():
        normalized = np.nan_to_num(row.to_numpy(float), nan=-9.87654321e99)
        signatures.append(hashlib.sha256(normalized.tobytes()).hexdigest())
    features["numeric_feature_signature"] = signatures
    duplicate_groups = features.groupby("numeric_feature_signature")["environment_id"].apply(list)
    duplicates = [group for group in duplicate_groups if len(group) > 1]
    schema = {
        "source_level": "hourly values spanning Sep 1 before harvest year to Aug 31",
        "source_variables": value_columns,
        "numeric_feature_columns": numeric_columns,
        "numeric_feature_dimension": len(numeric_columns),
        "base_temperature": base_temperature,
        "heat_threshold": heat_threshold,
        "imputation_and_scaling": "must be fitted on training environments only",
        "duplicate_numeric_feature_environment_groups": duplicates,
        "categorical_environment_one_hot": (
            "not included by default because an unseen one-hot category provides no ENV/G_AND_E "
            "extrapolation signal"
        ),
    }
    return features, schema


def audit_environment(
    frame: pd.DataFrame,
    phenotype: pd.DataFrame,
    features: pd.DataFrame,
    schema: dict[str, object],
) -> dict[str, object]:
    value_columns = [column for column in frame.columns if column.endswith("_values")]
    missingness: dict[str, dict[str, object]] = {}
    for column in value_columns:
        rates: dict[str, float] = {}
        missing = 0
        total = 0
        lengths: list[int] = []
        for _, row in frame.iterrows():
            array = np.asarray(row[column], dtype=float)
            finite = np.isfinite(array)
            rates[str(row["yearsite_uid"])] = float((~finite).mean())
            missing += int((~finite).sum())
            total += int(array.size)
            lengths.append(int(array.size))
        missingness[column] = {
            "overall_missing_rate": float(missing / total) if total else np.nan,
            "minimum_environment_missing_rate": min(rates.values()),
            "maximum_environment_missing_rate": max(rates.values()),
            "environment_missing_rates": rates,
            "sequence_length_min": min(lengths),
            "sequence_length_max": max(lengths),
        }

    numeric_columns = list(schema["numeric_feature_columns"])
    constant_columns = [
        column
        for column in numeric_columns
        if features[column].fillna(-9.87654321e99).nunique(dropna=False) <= 1
    ]
    signature_groups: defaultdict[tuple[object, ...], list[str]] = defaultdict(list)
    for column in numeric_columns:
        key = tuple(
            None if pd.isna(value) else round(float(value), 12)
            for value in features[column]
        )
        signature_groups[key].append(column)
    duplicate_columns = [
        columns for columns in signature_groups.values() if len(columns) > 1
    ]
    environment_ids = set(frame["yearsite_uid"].astype(str))
    phenotype_ids = set(phenotype["yearsite_uid"].astype(str))
    return {
        "raw_object_type": f"{type(frame).__module__}.{type(frame).__name__}",
        "raw_shape": list(frame.shape),
        "raw_columns": list(frame.columns),
        "environment_ids": sorted(environment_ids),
        "phenotype_environment_ids": sorted(phenotype_ids),
        "environment_id_intersection": len(environment_ids & phenotype_ids),
        "environment_only_ids": sorted(environment_ids - phenotype_ids),
        "phenotype_only_ids": sorted(phenotype_ids - environment_ids),
        "scalar_numeric_columns": ["harvest_year"],
        "categorical_or_identifier_columns": ["yearsite_uid"],
        "weather_value_columns": value_columns,
        "date_sequence_columns": [
            column for column in frame.columns if column.endswith("_dates")
        ],
        "time_sequence_columns": [
            column for column in frame.columns if column.endswith("_times")
        ],
        "raw_sequence_missingness": missingness,
        "output_shape": list(features.shape),
        "numeric_feature_dimension": len(numeric_columns),
        "constant_numeric_feature_columns": constant_columns,
        "duplicate_numeric_feature_column_groups": duplicate_columns,
        "duplicate_numeric_feature_environment_groups": schema[
            "duplicate_numeric_feature_environment_groups"
        ],
        "available_information": {
            "year": ["harvest_year"],
            "weather": value_columns,
            "soil": ["temperature_soil_5cm_values"],
            "location": [],
            "management": [],
        },
        "leakage_review": [
            "environment_id and numeric_feature_signature are identifiers/QC fields and must not be treated as continuous model features.",
            "harvest_year may act as an environment proxy; include it only as an explicit design choice.",
            "The Sep-to-Aug source window may include weather after the measured phenotype or harvest; trial-specific biological windows should be defined before formal training.",
            "No phenotype value or original split label is present in the environment pickle.",
        ],
        "imputation_and_scaling": (
            "No imputation or standardization was fitted. Fit both inside each training fold only."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fip-root", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--environment-pkl", type=Path)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir() / "server_ready")
    parser.add_argument("--base-temperature", type=float, default=0.0)
    parser.add_argument("--heat-threshold", type=float, default=30.0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logger = configure_logging(args.verbose)
    sources = resolve_sources(args.fip_root, args.data_dir)
    environment_path = (args.environment_pkl or sources.environment_pkl).resolve()
    require_files([environment_path, sources.phenotype_pkl])
    output = ensure_output_dir(args.output_dir)
    frame = load_pickle_dataframe(environment_path)
    phenotype = load_pickle_dataframe(sources.phenotype_pkl)
    features, schema = make_features(frame, args.base_temperature, args.heat_threshold)
    audit = audit_environment(frame, phenotype, features, schema)
    features.to_csv(output / "environment_features_raw.csv", index=False)
    write_json(output / "environment_feature_schema.json", schema)
    write_json(output / "environment_audit_summary.json", audit)
    missing_lines = []
    for column, values in audit["raw_sequence_missingness"].items():
        missing_lines.append(
            f"| {column} | {values['sequence_length_min']}-{values['sequence_length_max']} | "
            f"{values['overall_missing_rate']:.2%} | "
            f"{values['maximum_environment_missing_rate']:.2%} |"
        )
    duplicate_column_text = (
        "; ".join(", ".join(group) for group in audit["duplicate_numeric_feature_column_groups"])
        or "None"
    )
    duplicate_environment_text = (
        "; ".join(", ".join(group) for group in audit["duplicate_numeric_feature_environment_groups"])
        or "None"
    )
    leakage_lines = "\n".join(f"- {item}" for item in audit["leakage_review"])
    report = f"""# Wheat environment audit

- Source: `{environment_path}`
- Object: `{audit['raw_object_type']}` with {audit['raw_shape'][0]} rows x {audit['raw_shape'][1]} columns.
- Environment IDs: {', '.join(audit['environment_ids'])}.
- Phenotype environment match: {audit['environment_id_intersection']}/{len(audit['environment_ids'])}; environment-only IDs: {audit['environment_only_ids']}; phenotype-only IDs: {audit['phenotype_only_ids']}.
- Raw scalar numeric field: `harvest_year`; categorical/identifier field: `yearsite_uid`.
- Raw sequence fields: {len(audit['weather_value_columns'])} weather/soil-temperature value arrays, {len(audit['date_sequence_columns'])} date arrays and {len(audit['time_sequence_columns'])} time arrays.
- Derived output: {audit['output_shape'][0]} environments x {audit['numeric_feature_dimension']} numeric features, plus identifiers, season dates and a QC signature.
- Constant numeric features: {len(audit['constant_numeric_feature_columns'])}.
- Exact duplicate numeric-feature column groups: {duplicate_column_text}.
- Environments with identical numeric feature vectors: {duplicate_environment_text}.
- No location coordinate, soil-property or management field is present; `temperature_soil_5cm` is a weather-sensor series rather than a soil-property measurement.

## Raw sequence missingness

| Variable | Sequence length | Overall missing | Maximum environment missing |
|---|---:|---:|---:|
{chr(10).join(missing_lines)}

## Leakage and preprocessing review

{leakage_lines}

`environment_features_raw.csv` is deliberately unstandardized and unimputed. Missing-value handling, feature selection and scaling must be fitted separately inside each fold's training environments.
"""
    (default_output_dir() / "environment_audit_report.md").write_text(
        report, encoding="utf-8"
    )
    save_run_config(default_output_dir(), Path(__file__).name, vars(args), sources)
    logger.info(
        "Wrote %d environments x %d numeric features",
        len(features),
        schema["numeric_feature_dimension"],
    )


if __name__ == "__main__":
    main()
