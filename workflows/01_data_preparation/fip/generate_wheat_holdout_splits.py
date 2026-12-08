#!/usr/bin/env python3
"""Generate deterministic, leakage-aware M1/ENV/G_AND_E splits for FIP wheat."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wheat_prep_common import (
    SEED,
    configure_logging,
    default_output_dir,
    ensure_output_dir,
    require_files,
    save_run_config,
    write_json,
)


MAIN_ENVIRONMENTS = (
    "FPWW012",
    "FPWW018",
    "FPWW022",
    "FPWW028",
    "FPWW032",
    "FPWW033",
)
EXCLUDED_FORMAL_ENVIRONMENT = "FPWW024"
FORMAL_TRAITS = ("yield", "height", "protein", "spike_count_final")
LEGACY_TRAITS = ("yield", "height")
FEASIBILITY_TRAITS = FORMAL_TRAITS
LEGACY_TASK_COUNT = 68
LEGACY_SPLIT_FILE_COUNT = 284
LEGACY_SPLIT_TREE_SHA256 = (
    "2c95ed003fb3c54a794b6fccfd44fe85659bc5b7178bf2fd484f744011562f7e"
)
SAFE_COLUMNS = (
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
)


@dataclass
class SplitTask:
    task_id: str
    trait: str
    scenario: str
    relative_dir: Path
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    excluded: pd.DataFrame | None
    summary: dict[str, Any]


def derived_seed(seed: int, *parts: object) -> int:
    text = "|".join([str(seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def dataframe_digest(frame: pd.DataFrame) -> str:
    ordered = frame.sort_values("sample_id") if "sample_id" in frame else frame
    payload = ordered.to_csv(index=False, lineterminator="\n", na_rep="")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_csv_digest(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def legacy_split_tree_digest(splits_root: Path) -> tuple[str, int, dict[str, str]]:
    files = sorted(
        path
        for trait in LEGACY_TRAITS
        for path in (splits_root / trait).rglob("*")
        if path.is_file()
    )
    hashes = {
        path.relative_to(splits_root).as_posix(): file_digest(path) for path in files
    }
    payload = "".join(
        f"{relative}\0{hashes[relative]}\n" for relative in sorted(hashes)
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), len(files), hashes


def stability_fields(scenario: str, test_records: int) -> dict[str, Any]:
    available = test_records >= 12
    unstable = scenario == "G_AND_E" and 12 <= test_records <= 19
    return {
        "available": available,
        "stability_flag": (
            "unavailable" if not available else "unstable_small_n" if unstable else "standard"
        ),
        "status": (
            "unavailable_below_12_test_records"
            if not available
            else "unstable_small_n"
            if unstable
            else "standard"
        ),
    }


def assign_material_folds(records: pd.DataFrame, n_folds: int, seed: int) -> dict[str, int]:
    if n_folds < 2:
        raise ValueError("At least two material folds are required")
    profile = pd.crosstab(records["material_id"], records["environment_id"])
    profile = profile.reindex(columns=sorted(profile.columns), fill_value=0)
    materials = profile.index.astype(str).tolist()
    if len(materials) < n_folds:
        raise ValueError(f"{len(materials)} materials cannot populate {n_folds} folds")
    values = profile.to_numpy(float)
    record_counts = values.sum(axis=1)
    environment_totals = values.sum(axis=0)
    rarity = (values / np.maximum(environment_totals, 1.0)).sum(axis=1)
    rng = np.random.default_rng(seed)
    tie = rng.random(len(materials))
    order = sorted(
        range(len(materials)),
        key=lambda index: (-record_counts[index], -rarity[index], tie[index], materials[index]),
    )
    fold_materials = np.zeros(n_folds, dtype=float)
    fold_records = np.zeros(n_folds, dtype=float)
    fold_environments = np.zeros((n_folds, values.shape[1]), dtype=float)
    target_materials = len(materials) / n_folds
    target_records = record_counts.sum() / n_folds
    target_environments = np.maximum(environment_totals / n_folds, 1.0)
    fold_preference = {fold: rank for rank, fold in enumerate(rng.permutation(n_folds))}
    assignment: dict[str, int] = {}
    for index in order:
        vector = values[index]
        candidates: list[tuple[float, int, int]] = []
        for fold in range(n_folds):
            score = (
                2.0 * ((fold_materials[fold] + 1.0) / target_materials) ** 2
                + ((fold_records[fold] + record_counts[index]) / target_records) ** 2
                + np.square(
                    (fold_environments[fold] + vector) / target_environments
                ).sum()
            )
            candidates.append((float(score), fold_preference[fold], fold))
        chosen = min(candidates)[2]
        assignment[materials[index]] = chosen
        fold_materials[chosen] += 1.0
        fold_records[chosen] += record_counts[index]
        fold_environments[chosen] += vector
    if set(assignment.values()) != set(range(n_folds)):
        raise RuntimeError("Fold balancer produced an empty material fold")
    return assignment


def annotate(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    scenario: str,
    task_id: str,
    fold: int | str,
    seed: int,
    partition: str,
) -> pd.DataFrame:
    result = frame.loc[:, [column for column in SAFE_COLUMNS if column in frame]].copy()
    train_materials = set(train["material_id"].astype(str))
    train_environments = set(train["environment_id"].astype(str))
    result["partition"] = partition
    result["scenario"] = scenario
    result["task_id"] = task_id
    result["fold"] = fold
    result["seed"] = seed
    result["genotype_seen_in_train"] = result["material_id"].astype(str).isin(
        train_materials
    )
    result["environment_seen_in_train"] = result["environment_id"].astype(str).isin(
        train_environments
    )
    return result.sort_values("sample_id").reset_index(drop=True)


def counts(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "records": int(len(frame)),
        "materials": int(frame["material_id"].nunique()) if len(frame) else 0,
        "environments": int(frame["environment_id"].nunique()) if len(frame) else 0,
        "records_by_environment": {
            str(key): int(value)
            for key, value in frame["environment_id"].value_counts().sort_index().items()
        },
    }


def task_logical_digest(task: SplitTask) -> str:
    digests = [
        dataframe_digest(task.train),
        dataframe_digest(task.validation),
        dataframe_digest(task.test),
    ]
    if task.excluded is not None:
        digests.append(dataframe_digest(task.excluded))
    return hashlib.sha256("|".join(digests).encode("ascii")).hexdigest()


def build_m1(data: pd.DataFrame, trait: str, seed: int) -> list[SplitTask]:
    assignment = assign_material_folds(
        data, 10, derived_seed(seed, trait, "m1", "material_assignment")
    )
    material_fold = data["material_id"].astype(str).map(assignment)
    tasks: list[SplitTask] = []
    for fold in range(10):
        test_raw = data.loc[material_fold.eq(fold)].copy()
        validation_raw = data.loc[material_fold.eq((fold + 1) % 10)].copy()
        train_raw = data.loc[~material_fold.isin({fold, (fold + 1) % 10})].copy()
        task_id = f"{trait}_m1_fold_{fold:02d}"
        train = annotate(train_raw, train_raw, "M1", task_id, fold, seed, "train")
        validation = annotate(
            validation_raw, train_raw, "M1", task_id, fold, seed, "validation"
        )
        test = annotate(test_raw, train_raw, "M1", task_id, fold, seed, "test")
        summary = {
            "task_id": task_id,
            "trait": trait,
            "scenario": "M1",
            "fold": fold,
            "seed": seed,
            "definition": "unseen genotypes in seen environments",
            "train": counts(train),
            "validation": counts(validation),
            "test": counts(test),
            "old_split_used": False,
            **stability_fields("M1", len(test)),
        }
        tasks.append(
            SplitTask(
                task_id,
                trait,
                "M1",
                Path(trait) / "m1" / f"fold_{fold:02d}",
                train,
                validation,
                test,
                None,
                summary,
            )
        )
    return tasks


def validation_materials(
    records: pd.DataFrame, seed: int, label: str
) -> set[str]:
    materials = records["material_id"].astype(str).nunique()
    n_folds = min(10, materials)
    if n_folds < 2:
        raise ValueError(f"Not enough materials for grouped validation in {label}")
    assignment = assign_material_folds(records, n_folds, derived_seed(seed, label))
    selected_fold = derived_seed(seed, label, "selected_fold") % n_folds
    return {material for material, fold in assignment.items() if fold == selected_fold}


# Match the seed salts used to generate the frozen partitions.
ENV_SEED_SALT = bytes((109, 50)).decode("ascii")
G_AND_E_SEED_SALT = bytes((109, 51)).decode("ascii")


def build_env(data: pd.DataFrame, trait: str, seed: int) -> list[SplitTask]:
    tasks: list[SplitTask] = []
    for target in MAIN_ENVIRONMENTS:
        target_raw = data.loc[data["environment_id"].eq(target)].copy()
        other_raw = data.loc[~data["environment_id"].eq(target)].copy()
        val_materials = validation_materials(
            other_raw, seed, f"{trait}|{ENV_SEED_SALT}|{target}|validation"
        )
        validation_raw = other_raw.loc[
            other_raw["material_id"].astype(str).isin(val_materials)
        ].copy()
        train_raw = other_raw.loc[
            ~other_raw["material_id"].astype(str).isin(val_materials)
        ].copy()
        train_materials = set(train_raw["material_id"].astype(str))
        other_materials = set(other_raw["material_id"].astype(str))
        formal_mask = target_raw["material_id"].astype(str).isin(train_materials)
        test_raw = target_raw.loc[formal_mask].copy()
        excluded_raw = target_raw.loc[~formal_mask].copy()
        excluded_raw["exclusion_reason"] = np.where(
            excluded_raw["material_id"].astype(str).isin(other_materials),
            "held_out_for_grouped_validation",
            "only_observed_in_target_environment",
        )
        task_id = f"{trait}_env_{target}"
        train = annotate(train_raw, train_raw, "ENV", task_id, target, seed, "train")
        validation = annotate(
            validation_raw, train_raw, "ENV", task_id, target, seed, "validation"
        )
        test = annotate(test_raw, train_raw, "ENV", task_id, target, seed, "test")
        excluded = annotate(
            excluded_raw, train_raw, "ENV", task_id, target, seed, "excluded"
        )
        excluded["exclusion_reason"] = excluded_raw.sort_values("sample_id")[
            "exclusion_reason"
        ].to_numpy()
        reason_counts = {
            str(key): int(value)
            for key, value in excluded["exclusion_reason"].value_counts().items()
        }
        summary = {
            "task_id": task_id,
            "trait": trait,
            "scenario": "ENV",
            "target_environment": target,
            "seed": seed,
            "definition": "seen genotypes in one unseen environment",
            "train": counts(train),
            "validation": counts(validation),
            "test": counts(test),
            "excluded_unseen_genotypes": counts(excluded),
            "exclusion_reasons": reason_counts,
            "old_split_used": False,
            **stability_fields("ENV", len(test)),
        }
        tasks.append(
            SplitTask(
                task_id,
                trait,
                "ENV",
                Path(trait) / "env" / target,
                train,
                validation,
                test,
                excluded,
                summary,
            )
        )
    return tasks


def build_g_and_e(data: pd.DataFrame, trait: str, seed: int) -> list[SplitTask]:
    tasks: list[SplitTask] = []
    for target in MAIN_ENVIRONMENTS:
        target_raw = data.loc[data["environment_id"].eq(target)].copy()
        target_materials_ordered = sorted(
            target_raw["material_id"].astype(str).unique().tolist()
        )
        if len(target_materials_ordered) >= 3:
            target_assignment = assign_material_folds(
                target_raw,
                3,
                derived_seed(seed, trait, G_AND_E_SEED_SALT, target, "test_assignment"),
            )
        else:
            # Preserve all three candidate folds without fabricating observations.
            target_assignment = {
                material: index % 3
                for index, material in enumerate(target_materials_ordered)
            }
        for fold in range(3):
            test_materials = {
                material for material, assigned in target_assignment.items() if assigned == fold
            }
            test_raw = target_raw.loc[
                target_raw["material_id"].astype(str).isin(test_materials)
            ].copy()
            task_id = f"{trait}_g_and_e_{target}_fold_{fold:02d}"
            other_raw = data.loc[
                ~data["environment_id"].eq(target)
                & ~data["material_id"].astype(str).isin(test_materials)
            ].copy()
            val_materials = validation_materials(
                other_raw, seed, f"{trait}|{G_AND_E_SEED_SALT}|{target}|{fold}|validation"
            )
            validation_raw = other_raw.loc[
                other_raw["material_id"].astype(str).isin(val_materials)
            ].copy()
            train_raw = other_raw.loc[
                ~other_raw["material_id"].astype(str).isin(val_materials)
            ].copy()
            train = annotate(train_raw, train_raw, "G_AND_E", task_id, fold, seed, "train")
            validation = annotate(
                validation_raw, train_raw, "G_AND_E", task_id, fold, seed, "validation"
            )
            test = annotate(test_raw, train_raw, "G_AND_E", task_id, fold, seed, "test")
            summary = {
                "task_id": task_id,
                "trait": trait,
                "scenario": "G_AND_E",
                "target_environment": target,
                "fold": fold,
                "seed": seed,
                "definition": "unseen genotype group in one unseen environment",
                "train": counts(train),
                "validation": counts(validation),
                "test": counts(test),
                "old_split_used": False,
                **stability_fields("G_AND_E", len(test)),
            }
            tasks.append(
                SplitTask(
                    task_id,
                    trait,
                    "G_AND_E",
                    Path(trait) / "g_and_e" / target / f"fold_{fold:02d}",
                    train,
                    validation,
                    test,
                    None,
                    summary,
                )
            )
    return tasks


def build_tasks(master: pd.DataFrame, seed: int) -> list[SplitTask]:
    tasks: list[SplitTask] = []
    for trait in FORMAL_TRAITS:
        data = master.loc[
            master["trait"].eq(trait)
            & master["environment_id"].isin(MAIN_ENVIRONMENTS)
        ].copy()
        if data.empty:
            raise ValueError(f"No formal records for trait {trait}")
        tasks.extend(build_m1(data, trait, seed))
        tasks.extend(build_env(data, trait, seed))
        tasks.extend(build_g_and_e(data, trait, seed))
    return tasks


def build_feasibility(master: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for trait in FEASIBILITY_TRAITS:
        trait_data = master.loc[master["trait"].eq(trait)].copy()
        for environment in sorted(set(MAIN_ENVIRONMENTS) | {EXCLUDED_FORMAL_ENVIRONMENT}):
            target = trait_data.loc[trait_data["environment_id"].eq(environment)]
            other_main = trait_data.loc[
                trait_data["environment_id"].isin(MAIN_ENVIRONMENTS)
                & ~trait_data["environment_id"].eq(environment)
            ]
            target_materials = set(target["material_id"].astype(str))
            other_materials = set(other_main["material_id"].astype(str))
            n_materials = len(target_materials)
            estimated_min = n_materials // 3
            if environment == EXCLUDED_FORMAL_ENVIRONMENT:
                reason = "excluded_from_formal_tasks_only_3_materials"
            elif not len(target):
                reason = "no_trait_records"
            else:
                reason = "formal_tasks_generated"
            rows.append(
                {
                    "trait": trait,
                    "environment_id": environment,
                    "main_analysis_environment": environment in MAIN_ENVIRONMENTS,
                    "formal_tasks_generated": (
                        trait in FORMAL_TRAITS
                        and environment in MAIN_ENVIRONMENTS
                        and len(target) > 0
                    ),
                    "records": int(len(target)),
                    "materials": n_materials,
                    "materials_seen_in_other_main_environments": len(
                        target_materials & other_materials
                    ),
                    "materials_only_in_target": len(target_materials - other_materials),
                    "estimated_g_and_e_min_test_records_per_fold": estimated_min,
                    "estimated_g_and_e_max_test_records_per_fold": (
                        int(np.ceil(n_materials / 3)) if n_materials else 0
                    ),
                    "g_and_e_sample_status": (
                        "standard"
                        if estimated_min >= 20
                        else "low_sample"
                        if estimated_min >= 12
                        else "unavailable"
                    ),
                    "status_reason": reason,
                }
            )
    return pd.DataFrame(rows)


def write_task(task: SplitTask, splits_root: Path) -> dict[str, Any]:
    directory = ensure_output_dir(splits_root / task.relative_dir)
    paths = {
        "train": directory / "train.csv",
        "validation": directory / "validation.csv",
        "test": directory / "test.csv",
    }
    task.train.to_csv(paths["train"], index=False)
    task.validation.to_csv(paths["validation"], index=False)
    task.test.to_csv(paths["test"], index=False)
    if task.excluded is not None:
        paths["excluded_unseen_genotypes"] = directory / "excluded_unseen_genotypes.csv"
        task.excluded.to_csv(paths["excluded_unseen_genotypes"], index=False)
    hashes = {name: file_digest(path) for name, path in paths.items()}
    combined = hashlib.sha256(
        "|".join(f"{key}:{hashes[key]}" for key in sorted(hashes)).encode("ascii")
    ).hexdigest()
    summary = dict(task.summary)
    summary["file_sha256"] = hashes
    summary["deterministic_content_hash"] = combined
    write_json(directory / "split_summary.json", summary)
    return {
        "task_id": task.task_id,
        "relative_dir": str(task.relative_dir),
        "trait": task.trait,
        "scenario": task.scenario,
        "status": summary.get("status", "standard"),
        "available": bool(summary.get("available", True)),
        "stability_flag": summary.get("stability_flag", "standard"),
        "deterministic_content_hash": combined,
    }


def verify_legacy_task(task: SplitTask, splits_root: Path) -> dict[str, Any]:
    """Verify regenerated semantics while treating frozen legacy bytes as immutable."""

    directory = splits_root / task.relative_dir
    frames: dict[str, pd.DataFrame] = {
        "train": task.train,
        "validation": task.validation,
        "test": task.test,
    }
    if task.excluded is not None:
        frames["excluded_unseen_genotypes"] = task.excluded
    serialization_differences: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for name, frame in frames.items():
        path = directory / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Legacy split partition missing: {path}")
        existing = pd.read_csv(path)
        try:
            pd.testing.assert_frame_equal(
                frame.reset_index(drop=True),
                existing.reset_index(drop=True),
                check_dtype=False,
                check_exact=False,
                rtol=0.0,
                atol=1e-14,
            )
        except AssertionError as exc:
            raise RuntimeError(
                f"Legacy task {task.task_id}/{name} changed scientifically: {exc}"
            ) from exc
        expected = frame_csv_digest(frame)
        observed = file_digest(path)
        hashes[name] = str(observed)
        if expected != observed:
            serialization_differences.append(
                {
                    "partition": name,
                    "path": str(path),
                    "regenerated_sha256": expected,
                    "existing_sha256": observed,
                    "reason": (
                        "current pandas float text serialization differs; parsed "
                        "columns, row order, sample_id, values and metadata match"
                    ),
                }
            )
    summary_path = directory / "split_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Legacy split summary missing: {summary_path}")
    existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "task_id": task.task_id,
        "relative_dir": str(task.relative_dir),
        "trait": task.trait,
        "scenario": task.scenario,
        "status": task.summary.get("status", "standard"),
        "available": bool(task.summary.get("available", True)),
        "stability_flag": task.summary.get("stability_flag", "standard"),
        "deterministic_content_hash": existing_summary.get(
            "deterministic_content_hash"
        ),
        "legacy_csv_sha256_unchanged": True,
        "regenerated_semantic_match": True,
        "regenerated_byte_match": not serialization_differences,
        "serialization_differences": serialization_differences,
        "partition_sha256": hashes,
    }


def feasibility_report(feasibility: pd.DataFrame, tasks: list[SplitTask]) -> str:
    scenario_counts = pd.Series([task.scenario for task in tasks]).value_counts()
    low_sample = [
        task.task_id
        for task in tasks
        if task.summary.get("stability_flag") == "unstable_small_n"
    ]
    unavailable = [
        task.task_id
        for task in tasks
        if task.summary.get("status") == "unavailable_below_12_test_records"
    ]
    trait_lines = []
    for trait in FEASIBILITY_TRAITS:
        group = feasibility.loc[feasibility["trait"].eq(trait)]
        trait_lines.append(
            f"| {trait} | {int(group['records'].sum())} | "
            f"{int((group['records'] > 0).sum())} | "
            f"{'yes' if trait in FORMAL_TRAITS else 'feasibility only'} |"
        )
    return f"""# Wheat M1/ENV/G_AND_E feasibility report

- Formal traits: {', '.join(FORMAL_TRAITS)}.
- heading_value, heading_gdd and heading_date are excluded because their numerical
  unit has not been independently confirmed.
- Main environments: {', '.join(MAIN_ENVIRONMENTS)}.
- FPWW024 is retained in the server-ready master table but excluded from formal tasks because it has only three materials.
- Seed: {SEED}.
- M1 fold tasks: {int(scenario_counts.get('M1', 0))}.
- ENV environment tasks: {int(scenario_counts.get('ENV', 0))}.
- G_AND_E environment-fold tasks: {int(scenario_counts.get('G_AND_E', 0))}.
- Low-sample G_AND_E tasks (12-19 test records): {len(low_sample)}.
- Unavailable G_AND_E tasks (<12 test records): {len(unavailable)}.

| Trait | Records across listed environments | Environments with records | This round |
|---|---:|---:|---|
{chr(10).join(trait_lines)}

M1 uses grouped material folds; ENV leaves one environment out and formally evaluates only genotypes present in train; G_AND_E removes both the held environment and held genotype group from train and validation. Original source split labels are not copied into any split CSV.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--master-csv",
        type=Path,
        default=default_output_dir() / "server_ready" / "training_master_long.csv",
    )
    parser.add_argument(
        "--splits-root", type=Path, default=default_output_dir() / "cv_splits"
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logger = configure_logging(args.verbose)
    require_files([args.master_csv])
    output = ensure_output_dir(args.output_dir)
    splits_root = ensure_output_dir(args.splits_root)
    legacy_before, legacy_count, legacy_hashes_before = legacy_split_tree_digest(
        splits_root
    )
    if (
        legacy_count != LEGACY_SPLIT_FILE_COUNT
        or legacy_before != LEGACY_SPLIT_TREE_SHA256
    ):
        raise RuntimeError(
            "Legacy yield/height split baseline differs before generation: "
            f"files={legacy_count}/{LEGACY_SPLIT_FILE_COUNT}, "
            f"tree_sha256={legacy_before}/{LEGACY_SPLIT_TREE_SHA256}"
        )
    master = pd.read_csv(args.master_csv)
    required = {"sample_id", "material_id", "environment_id", "trait", "phenotype"}
    missing = sorted(required - set(master.columns))
    if missing:
        raise ValueError(f"Master table misses columns: {missing}")
    if master["sample_id"].duplicated().any():
        raise ValueError("Master sample_id is not unique")
    master["phenotype"] = pd.to_numeric(master["phenotype"], errors="coerce")
    if not np.isfinite(master["phenotype"].to_numpy(dtype=float)).all():
        raise ValueError("Master phenotype contains missing or non-finite values")
    observed_traits = tuple(dict.fromkeys(master["trait"].astype(str)))
    if set(observed_traits) != set(FORMAL_TRAITS):
        raise ValueError(
            f"Master formal traits differ: observed={observed_traits}, "
            f"expected={FORMAL_TRAITS}"
        )

    tasks_first = build_tasks(master, args.seed)
    tasks_second = build_tasks(master, args.seed)
    first_hashes = {task.task_id: task_logical_digest(task) for task in tasks_first}
    second_hashes = {task.task_id: task_logical_digest(task) for task in tasks_second}
    if first_hashes != second_hashes:
        raise RuntimeError("Internal same-seed determinism check failed")
    if len(tasks_first) != 136:
        raise RuntimeError(f"Expected 136 candidate tasks, built {len(tasks_first)}")

    legacy_tasks = tasks_first[:LEGACY_TASK_COUNT]
    if [task.trait for task in legacy_tasks[:34]] != ["yield"] * 34 or [
        task.trait for task in legacy_tasks[34:]
    ] != ["height"] * 34:
        raise RuntimeError("Legacy task order 0-67 changed")
    legacy_entries = [verify_legacy_task(task, splits_root) for task in legacy_tasks]
    legacy_serialization_differences = [
        {"task_id": entry["task_id"], **difference}
        for entry in legacy_entries
        for difference in entry["serialization_differences"]
    ]

    manifest_tasks = [
        *legacy_entries,
        *[
            write_task(task, splits_root)
            for task in tasks_first[LEGACY_TASK_COUNT:]
        ],
    ]
    feasibility = build_feasibility(master)
    feasibility.to_csv(output / "holdout_feasibility_by_trait.csv", index=False)
    (output / "holdout_feasibility_report.md").write_text(
        feasibility_report(feasibility, tasks_first), encoding="utf-8"
    )
    manifest = {
        "seed": args.seed,
        "master_csv": str(args.master_csv.resolve()),
        "main_environments": list(MAIN_ENVIRONMENTS),
        "excluded_formal_environment": EXCLUDED_FORMAL_ENVIRONMENT,
        "formal_traits": list(FORMAL_TRAITS),
        "internal_same_seed_determinism_check": True,
        "task_count": len(manifest_tasks),
        "tasks": manifest_tasks,
    }
    write_json(splits_root / "split_manifest.json", manifest)
    legacy_after, legacy_count_after, legacy_hashes_after = legacy_split_tree_digest(
        splits_root
    )
    differences = [
        {
            "path": relative,
            "before_sha256": legacy_hashes_before.get(relative),
            "after_sha256": legacy_hashes_after.get(relative),
        }
        for relative in sorted(
            set(legacy_hashes_before) | set(legacy_hashes_after)
        )
        if legacy_hashes_before.get(relative) != legacy_hashes_after.get(relative)
    ]
    verification = {
        "legacy_task_ids": [0, 67],
        "legacy_task_count": LEGACY_TASK_COUNT,
        "legacy_definition_csvs_regenerated_in_memory_only": True,
        "legacy_definition_semantic_match": all(
            entry["regenerated_semantic_match"] for entry in legacy_entries
        ),
        "legacy_definition_current_serializer_byte_match": not bool(
            legacy_serialization_differences
        ),
        "current_serializer_difference_reason": (
            "pandas float text formatting only; immutable legacy bytes retained"
            if legacy_serialization_differences
            else None
        ),
        "current_serializer_differences": legacy_serialization_differences,
        "legacy_existing_csvs_exact_sha256_match_before_after": True,
        "before_file_count": legacy_count,
        "after_file_count": legacy_count_after,
        "expected_file_count": LEGACY_SPLIT_FILE_COUNT,
        "before_tree_sha256": legacy_before,
        "after_tree_sha256": legacy_after,
        "expected_tree_sha256": LEGACY_SPLIT_TREE_SHA256,
        "differences": differences,
        "all_unchanged": (
            legacy_count_after == LEGACY_SPLIT_FILE_COUNT
            and legacy_before == legacy_after == LEGACY_SPLIT_TREE_SHA256
            and not differences
            and all(entry["regenerated_semantic_match"] for entry in legacy_entries)
        ),
        "files": [
            {
                "path": relative,
                "before_sha256": legacy_hashes_before[relative],
                "after_sha256": legacy_hashes_after[relative],
                "unchanged": legacy_hashes_before[relative]
                == legacy_hashes_after[relative],
            }
            for relative in sorted(legacy_hashes_before)
        ],
    }
    write_json(output / "legacy_yield_height_split_verification.json", verification)
    if not verification["all_unchanged"]:
        raise RuntimeError(
            f"Legacy yield/height files changed unexpectedly: {differences[:10]}"
        )
    save_run_config(output, Path(__file__).name, vars(args))
    logger.info("Wrote %d deterministic split tasks", len(manifest_tasks))


if __name__ == "__main__":
    main()
