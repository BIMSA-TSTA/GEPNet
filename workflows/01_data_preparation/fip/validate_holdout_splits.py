#!/usr/bin/env python3
"""Validate FIP wheat M1/ENV/G_AND_E files for leakage, mappings and hashes."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from wheat_prep_common import (
    configure_logging,
    default_output_dir,
    ensure_output_dir,
    require_files,
    save_run_config,
    write_json,
)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_partition(path: Path, expected: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "sample_id",
        "material_id",
        "environment_id",
        "trait",
        "phenotype",
        "partition",
        "scenario",
        "seed",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} misses columns {missing}")
    if len(frame) and set(frame["partition"].astype(str)) != {expected}:
        raise ValueError(f"{path} partition column is not uniformly {expected}")
    return frame


def disjoint(left: set[str], right: set[str]) -> bool:
    return not bool(left & right)


def validate_task(
    task_meta: dict[str, Any],
    splits_root: Path,
    genotype_materials: set[str],
    feature_environments: set[str],
) -> tuple[dict[str, Any], dict[str, set[str]] | None]:
    task_id = str(task_meta["task_id"])
    directory = splits_root / str(task_meta["relative_dir"])
    summary_path = directory / "split_summary.json"
    if not summary_path.is_file():
        return (
            {
                "task_id": task_id,
                "trait": task_meta.get("trait", ""),
                "scenario": task_meta.get("scenario", ""),
                "status": "missing_summary",
                "all_checks_passed": False,
                "errors": "missing split_summary.json",
            },
            None,
        )
    summary = pd.read_json(summary_path, typ="series").to_dict()
    if str(summary.get("status", "")) == "unavailable_below_12_test_records":
        return (
            {
                "task_id": task_id,
                "trait": summary.get("trait", ""),
                "scenario": summary.get("scenario", ""),
                "status": summary["status"],
                "all_checks_passed": True,
                "errors": "",
            },
            None,
        )
    errors: list[str] = []
    try:
        train = load_partition(directory / "train.csv", "train")
        validation = load_partition(directory / "validation.csv", "validation")
        test = load_partition(directory / "test.csv", "test")
    except Exception as exc:
        return (
            {
                "task_id": task_id,
                "trait": summary.get("trait", ""),
                "scenario": summary.get("scenario", ""),
                "status": "read_error",
                "all_checks_passed": False,
                "errors": str(exc),
            },
            None,
        )

    partitions = {"train": train, "validation": validation, "test": test}
    excluded_path = directory / "excluded_unseen_genotypes.csv"
    excluded = (
        load_partition(excluded_path, "excluded") if excluded_path.is_file() else None
    )
    if excluded is not None:
        partitions["excluded_unseen_genotypes"] = excluded

    for name, frame in partitions.items():
        if frame["sample_id"].duplicated().any():
            errors.append(f"{name}:duplicate_sample_id")
        phenotype = pd.to_numeric(frame["phenotype"], errors="coerce")
        if phenotype.isna().any():
            errors.append(f"{name}:missing_or_nonnumeric_phenotype")
        if not set(frame["material_id"].astype(str)).issubset(genotype_materials):
            errors.append(f"{name}:unmapped_material_id")
        if not set(frame["environment_id"].astype(str)).issubset(feature_environments):
            errors.append(f"{name}:unmapped_environment_id")
        forbidden = {"original_split", "original_splits"} & set(frame.columns)
        if forbidden:
            errors.append(f"{name}:old_split_columns_present")
        if "FPWW024" in set(frame["environment_id"].astype(str)):
            errors.append(f"{name}:FPWW024_in_formal_task")

    sample_sets = {
        name: set(frame["sample_id"].astype(str)) for name, frame in partitions.items()
    }
    partition_names = list(sample_sets)
    for left_index, left in enumerate(partition_names):
        for right in partition_names[left_index + 1 :]:
            if not disjoint(sample_sets[left], sample_sets[right]):
                errors.append(f"record_overlap:{left}:{right}")

    train_materials = set(train["material_id"].astype(str))
    validation_materials = set(validation["material_id"].astype(str))
    test_materials = set(test["material_id"].astype(str))
    train_environments = set(train["environment_id"].astype(str))
    validation_environments = set(validation["environment_id"].astype(str))
    test_environments = set(test["environment_id"].astype(str))
    scenario = str(summary["scenario"]).upper()

    if not disjoint(train_materials, validation_materials):
        errors.append("train_validation_material_overlap")
    if scenario == "M1":
        if not disjoint(test_materials, train_materials):
            errors.append("m1_test_train_material_overlap")
        if not disjoint(test_materials, validation_materials):
            errors.append("m1_test_validation_material_overlap")
        if not test_environments.issubset(train_environments):
            errors.append("m1_test_environment_not_seen_in_train")
    elif scenario == "ENV":
        if not disjoint(test_environments, train_environments):
            errors.append("env_test_train_environment_overlap")
        if not disjoint(test_environments, validation_environments):
            errors.append("env_test_validation_environment_overlap")
        if not test_materials.issubset(train_materials):
            errors.append("env_test_material_not_seen_in_train")
        target = str(summary["target_environment"])
        if test_environments != {target}:
            errors.append("env_test_environment_not_exact_target")
    elif scenario == "G_AND_E":
        if not disjoint(test_materials, train_materials):
            errors.append("g_and_e_test_train_material_overlap")
        if not disjoint(test_materials, validation_materials):
            errors.append("g_and_e_test_validation_material_overlap")
        if not disjoint(test_environments, train_environments):
            errors.append("g_and_e_test_train_environment_overlap")
        if not disjoint(test_environments, validation_environments):
            errors.append("g_and_e_test_validation_environment_overlap")
        target = str(summary["target_environment"])
        if test_environments != {target}:
            errors.append("g_and_e_test_environment_not_exact_target")
        if len(test) < 12:
            errors.append("g_and_e_test_below_12_records")
    else:
        errors.append(f"unknown_scenario:{scenario}")

    stored_hashes = summary.get("file_sha256", {})
    current_hashes: dict[str, str] = {}
    for name in ("train", "validation", "test", "excluded_unseen_genotypes"):
        path = directory / f"{name}.csv"
        if path.is_file():
            current_hashes[name] = file_digest(path)
    if current_hashes != stored_hashes:
        errors.append("stored_file_hash_mismatch")
    combined = hashlib.sha256(
        "|".join(
            f"{key}:{current_hashes[key]}" for key in sorted(current_hashes)
        ).encode("ascii")
    ).hexdigest()
    if combined != summary.get("deterministic_content_hash"):
        errors.append("combined_content_hash_mismatch")

    row = {
        "task_id": task_id,
        "trait": summary.get("trait", ""),
        "scenario": scenario,
        "target_environment": summary.get("target_environment", ""),
        "fold": summary.get("fold", ""),
        "status": summary.get("status", "available"),
        "train_records": len(train),
        "validation_records": len(validation),
        "test_records": len(test),
        "excluded_records": len(excluded) if excluded is not None else 0,
        "train_materials": len(train_materials),
        "validation_materials": len(validation_materials),
        "test_materials": len(test_materials),
        "test_environments": "|".join(sorted(test_environments)),
        "sample_ids_unique": all(
            not frame["sample_id"].duplicated().any() for frame in partitions.values()
        ),
        "record_sets_disjoint": not any(
            error.startswith("record_overlap:") for error in errors
        ),
        "all_materials_mapped": not any("unmapped_material" in error for error in errors),
        "all_environments_mapped": not any(
            "unmapped_environment" in error for error in errors
        ),
        "phenotypes_complete": not any("phenotype" in error for error in errors),
        "old_split_absent": not any("old_split" in error for error in errors),
        "hashes_match": not any("hash" in error for error in errors),
        "all_checks_passed": not errors,
        "errors": "|".join(errors),
    }
    grouping = {
        "test_materials": test_materials,
        "test_environments": test_environments,
    }
    return row, grouping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits-root", type=Path, default=default_output_dir() / "cv_splits"
    )
    parser.add_argument(
        "--material-index-csv",
        type=Path,
        default=default_output_dir()
        / "server_ready"
        / "genotype_mapped_only"
        / "material_id_index.csv",
    )
    parser.add_argument(
        "--environment-features-csv",
        type=Path,
        default=default_output_dir()
        / "server_ready"
        / "environment_features_raw.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logger = configure_logging(args.verbose)
    manifest_path = args.splits_root / "split_manifest.json"
    require_files(
        [manifest_path, args.material_index_csv, args.environment_features_csv]
    )
    output = ensure_output_dir(args.output_dir)
    manifest = pd.read_json(manifest_path, typ="series").to_dict()
    material_index = pd.read_csv(args.material_index_csv, dtype=str)
    environment_features = pd.read_csv(args.environment_features_csv, dtype=str)
    genotype_materials = set(material_index["material_id"].astype(str))
    feature_environments = set(environment_features["environment_id"].astype(str))
    rows: list[dict[str, Any]] = []
    g_and_e_groups: dict[tuple[str, str], list[tuple[str, set[str]]]] = {}
    for task_meta in manifest["tasks"]:
        row, grouping = validate_task(
            task_meta, args.splits_root, genotype_materials, feature_environments
        )
        rows.append(row)
        if grouping is not None and str(row["scenario"]).upper() == "G_AND_E":
            key = (str(row["trait"]), str(row["target_environment"]))
            g_and_e_groups.setdefault(key, []).append(
                (str(row["task_id"]), grouping["test_materials"])
            )

    cross_fold_errors: list[str] = []
    for (trait, environment), groups in g_and_e_groups.items():
        for left_index, (left_id, left_materials) in enumerate(groups):
            for right_id, right_materials in groups[left_index + 1 :]:
                if left_materials & right_materials:
                    cross_fold_errors.append(
                        f"{trait}:{environment}:{left_id}:{right_id}:test_material_overlap"
                    )
    if cross_fold_errors:
        for row in rows:
            if row["scenario"] == "G_AND_E":
                related = [
                    error
                    for error in cross_fold_errors
                    if error.startswith(
                        f"{row['trait']}:{row['target_environment']}:"
                    )
                ]
                if related:
                    row["all_checks_passed"] = False
                    row["errors"] = "|".join(
                        [value for value in [row["errors"], *related] if value]
                    )

    result = pd.DataFrame(rows).sort_values(
        ["trait", "scenario", "target_environment", "fold", "task_id"],
        na_position="first",
    )
    result.to_csv(output / "split_validation_summary.csv", index=False)
    overall = {
        "task_count": len(result),
        "passed_task_count": int(result["all_checks_passed"].sum()),
        "failed_task_count": int((~result["all_checks_passed"]).sum()),
        "all_checks_passed": bool(result["all_checks_passed"].all()),
        "g_and_e_cross_fold_test_material_disjoint": not cross_fold_errors,
        "g_and_e_cross_fold_errors": cross_fold_errors,
        "manifest_internal_same_seed_determinism_check": bool(
            manifest.get("internal_same_seed_determinism_check")
        ),
    }
    write_json(output / "split_validation_overall.json", overall)
    save_run_config(output, Path(__file__).name, vars(args))
    logger.info(
        "Validated %d tasks: %d passed, %d failed",
        len(result),
        overall["passed_task_count"],
        overall["failed_task_count"],
    )
    if not overall["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
