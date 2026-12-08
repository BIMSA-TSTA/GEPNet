#!/usr/bin/env python3
"""Build the compact, audited G2F task contract embedded in this transfer kit.

This provenance utility is not needed for normal Featurize execution.  It records
how the supplied GY and four-extension-trait source bundles were reduced to the
55 official ENV/G_AND_E GE-BiFormer tasks without changing task membership.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


TRAIT_ORDER = ["GY", "PH", "FT", "GTW", "GM"]
EXTENSION_TRAITS = {
    "PH": "plant_height",
    "FT": "flowering_time",
    "GTW": "grain_test_weight",
    "GM": "grain_moisture",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} missing columns: {sorted(missing)}")


def assert_finite(values, label: str) -> None:
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains NaN/Inf")


def canonical_records(
    frame: pd.DataFrame,
    *,
    label: str,
    target_column: str,
    genotype_lookup: dict[str, int],
    source_prefix: str | None = None,
) -> pd.DataFrame:
    require_columns(frame, {"Hybrid", "Env", target_column}, label)
    result = pd.DataFrame(
        {
            "source_row_id": (
                frame["source_row_id"].astype(str)
                if "source_row_id" in frame
                else [f"{source_prefix}{i:08d}" for i in range(len(frame))]
            ),
            "Hybrid": frame["Hybrid"].astype(str),
            "Env": frame["Env"].astype(str),
            "target": pd.to_numeric(frame[target_column], errors="raise"),
        }
    )
    mapped = result["Hybrid"].map(genotype_lookup)
    if mapped.isna().any():
        examples = result.loc[mapped.isna(), "Hybrid"].drop_duplicates().head(10)
        raise ValueError(f"{label} has unmatched genotype IDs: {examples.tolist()}")
    result["snp_row_index"] = mapped.astype(np.int32)
    if result["source_row_id"].duplicated().any():
        raise ValueError(f"{label} source_row_id is not unique")
    assert_finite(result["target"], f"{label} target")
    return result


def validate_envs(
    records: pd.DataFrame,
    environment_table: pd.DataFrame,
    label: str,
) -> None:
    available = set(environment_table["Env"].astype(str))
    missing = sorted(set(records["Env"].astype(str)) - available)
    if missing:
        raise ValueError(f"{label} missing environment features: {missing}")


def split_indices(
    split: pd.DataFrame,
    historical: pd.DataFrame,
    *,
    scenario: str,
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if scenario == "ENV":
        require_columns(
            split,
            {
                "row_index",
                "Hybrid",
                "Env",
                "split",
                "target_env",
                "hybrid_seen_in_other_envs",
            },
            label,
        )
        split = split.sort_values("row_index").reset_index(drop=True)
        index = split["row_index"].to_numpy(dtype=np.int64)
        expected = np.arange(len(historical), dtype=np.int64)
        if not np.array_equal(index, expected):
            raise ValueError(f"{label} row_index does not cover historical rows")
        if not np.array_equal(split["Hybrid"].astype(str), historical["Hybrid"]):
            raise ValueError(f"{label} Hybrid order differs from historical master")
        if not np.array_equal(split["Env"].astype(str), historical["Env"]):
            raise ValueError(f"{label} Env order differs from historical master")
        train = np.flatnonzero(split["split"].astype(str).eq("train"))
        validation = np.flatnonzero(
            split["split"].astype(str).eq("inner_validation")
        )
        test = np.flatnonzero(split["split"].astype(str).eq("target_test"))
        if min(len(train), len(validation), len(test)) == 0:
            raise ValueError(f"{label} has an empty ENV partition")
        return train, validation, test

    require_columns(
        split,
        {"row_index_in_train_df", "fold", "Hybrid", "Env"},
        label,
    )
    split = split.sort_values("row_index_in_train_df").reset_index(drop=True)
    index = split["row_index_in_train_df"].to_numpy(dtype=np.int64)
    expected = np.arange(len(historical), dtype=np.int64)
    if not np.array_equal(index, expected):
        raise ValueError(f"{label} row index does not cover historical rows")
    if not np.array_equal(split["Hybrid"].astype(str), historical["Hybrid"]):
        raise ValueError(f"{label} Hybrid order differs from historical master")
    if not np.array_equal(split["Env"].astype(str), historical["Env"]):
        raise ValueError(f"{label} Env order differs from historical master")
    if "split" in split:
        train = np.flatnonzero(split["split"].astype(str).eq("train"))
        validation = np.flatnonzero(
            split["split"].astype(str).eq("inner_validation")
        )
    else:
        folds = pd.to_numeric(split["fold"], errors="raise").to_numpy(dtype=int)
        train = np.flatnonzero(folds != 1)
        validation = np.flatnonzero(folds == 1)
    if min(len(train), len(validation)) == 0:
        raise ValueError(f"{label} has an empty G_AND_E train/validation partition")
    return train, validation, None


def compare_expected(
    expected_path: Path,
    canonical: pd.DataFrame,
    indices: np.ndarray,
    label: str,
) -> None:
    expected = pd.read_csv(
        expected_path,
        usecols=["source_row_id", "Hybrid", "Env", "target"],
        low_memory=False,
    )
    observed = canonical.iloc[indices].reset_index(drop=True)
    if len(expected) != len(observed):
        raise ValueError(f"{label} row count differs: {len(expected)} != {len(observed)}")
    for column in ("source_row_id", "Hybrid", "Env"):
        if not np.array_equal(
            expected[column].astype(str).to_numpy(),
            observed[column].astype(str).to_numpy(),
        ):
            raise ValueError(f"{label} {column} identity/order mismatch")
    target = pd.to_numeric(expected["target"], errors="raise").to_numpy(float)
    if not np.allclose(target, observed["target"].to_numpy(float), equal_nan=False):
        raise ValueError(f"{label} target mismatch")


def save_split(
    path: Path,
    train: np.ndarray,
    validation: np.ndarray,
    test: np.ndarray | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {
        "train_idx": np.asarray(train, dtype=np.int32),
        "validation_idx": np.asarray(validation, dtype=np.int32),
    }
    if test is not None:
        values["test_idx"] = np.asarray(test, dtype=np.int32)
    np.savez_compressed(path, **values)


def task_row(
    *,
    run_id: int,
    source_task_id: str,
    trait: str,
    trait_slug: str,
    scenario: str,
    target_environment: str,
    historical_path: str,
    external_path: str,
    split_path: str,
    train: np.ndarray,
    validation: np.ndarray,
    test_n: int,
) -> dict[str, object]:
    tail = target_environment if scenario == "ENV" else "external2022"
    return {
        "run_id": run_id,
        "source_task_id": source_task_id,
        "trait": trait,
        "trait_slug": trait_slug,
        "scenario": scenario,
        "target_environment": target_environment,
        "seed": 3407,
        "output_key": f"{trait.lower()}/{scenario.lower()}/{tail}",
        "historical_path": historical_path,
        "external_test_path": external_path,
        "split_npz": split_path,
        "train_n": int(len(train)),
        "validation_n": int(len(validation)),
        "test_n": int(test_n),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ld-root", type=Path, required=True)
    parser.add_argument("--gy-root", type=Path, required=True)
    parser.add_argument("--four-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    ld_root = args.ld_root.resolve()
    gy_root = args.gy_root.resolve()
    four_root = args.four_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    definition = json.loads(
        (four_root / "data/environment/environment_feature_definition.json")
        .read_text(encoding="utf-8")
    )
    env_columns = list(definition["ordered_source_columns"])
    if len(env_columns) != 34 or len(set(env_columns)) != 34:
        raise ValueError("EXGEP V3 environment contract is not exactly 34 features")

    historical_env = pd.read_csv(
        four_root / "data/environment/environment_features_historical.csv",
        low_memory=False,
    )
    external_env = pd.read_csv(
        four_root / "data/environment/environment_features_external2022.csv",
        low_memory=False,
    )
    for name, frame in (("historical", historical_env), ("external", external_env)):
        require_columns(frame, {"Env", *env_columns}, f"{name} environment table")
        if frame["Env"].astype(str).duplicated().any():
            raise ValueError(f"{name} environment IDs are not unique")
    historical_env[["Env", *env_columns]].to_csv(
        output_root / "environment_features_historical.csv", index=False
    )
    external_env[["Env", *env_columns]].to_csv(
        output_root / "environment_features_external2022.csv", index=False
    )
    shutil.copy2(
        four_root / "data/environment/environment_feature_definition.json",
        output_root / "environment_feature_definition.json",
    )

    train_index = pd.read_csv(ld_root / "hybrid_snp_train_index.csv")
    test_index = pd.read_csv(ld_root / "hybrid_snp_test_index.csv")
    for name, frame, expected in (
        ("train", train_index, 4421),
        ("test", test_index, 548),
    ):
        require_columns(frame, {"row_index", "Hybrid"}, f"{name} SNP index")
        if len(frame) != expected:
            raise ValueError(f"{name} SNP index rows: {len(frame)} != {expected}")
        if frame["Hybrid"].astype(str).duplicated().any():
            raise ValueError(f"{name} SNP Hybrid IDs are not unique")
    train_lookup = dict(
        zip(train_index["Hybrid"].astype(str), train_index["row_index"].astype(int))
    )
    test_lookup = dict(
        zip(test_index["Hybrid"].astype(str), test_index["row_index"].astype(int))
    )

    traits_dir = output_root / "traits"
    splits_dir = output_root / "splits"
    traits_dir.mkdir(exist_ok=True)
    splits_dir.mkdir(exist_ok=True)
    tasks: list[dict[str, object]] = []
    audit: dict[str, object] = {"traits": {}, "checks": {}}
    run_id = 0

    # GY uses the frozen portable 10 Env + 1 G&E manifest.
    gy_manifest = pd.read_csv(gy_root / "portable_task_manifest.csv", low_memory=False)
    selected_gy = gy_manifest.loc[gy_manifest["scenario"].isin(["ENV", "G_AND_E"])].copy()
    if len(selected_gy) != 11:
        raise ValueError(f"GY task count is {len(selected_gy)}, expected 11")
    gy_hist_source = gy_root / str(selected_gy.iloc[0]["historical_train_csv"])
    gy_hist_raw = pd.read_csv(
        gy_hist_source,
        usecols=["Hybrid", "Env", "Yield_Mg_ha"],
        low_memory=False,
    )
    gy_hist = canonical_records(
        gy_hist_raw,
        label="GY historical",
        target_column="Yield_Mg_ha",
        genotype_lookup=train_lookup,
        source_prefix="GYH_",
    )
    validate_envs(gy_hist, historical_env, "GY historical")
    gy_dir = traits_dir / "GY"
    gy_dir.mkdir()
    gy_hist_path = gy_dir / "historical.csv"
    gy_hist.to_csv(gy_hist_path, index=False)

    gy_g_and_e_row = selected_gy.loc[selected_gy["scenario"].eq("G_AND_E")].iloc[0]
    gy_external_raw = pd.read_csv(
        gy_root / str(gy_g_and_e_row["test_csv"]),
        usecols=["Hybrid", "Env", "Yield_Mg_ha"],
        low_memory=False,
    )
    gy_external = canonical_records(
        gy_external_raw,
        label="GY strict external",
        target_column="Yield_Mg_ha",
        genotype_lookup=test_lookup,
        source_prefix="GYE_",
    )
    validate_envs(gy_external, external_env, "GY strict external")
    gy_external_path = gy_dir / "external_g_and_e.csv"
    gy_external.to_csv(gy_external_path, index=False)

    for _, row in selected_gy.sort_values("task_id").iterrows():
        scenario = str(row["scenario"])
        split = pd.read_csv(gy_root / str(row["split_csv"]), low_memory=False)
        train, validation, test = split_indices(
            split,
            gy_hist,
            scenario=scenario,
            label=f"GY task {row['task_id']}",
        )
        split_rel = f"splits/run_{run_id:02d}.npz"
        save_split(output_root / split_rel, train, validation, test)
        test_n = len(gy_external) if scenario == "G_AND_E" else len(test)
        tasks.append(
            task_row(
                run_id=run_id,
                source_task_id=str(int(row["task_id"])),
                trait="GY",
                trait_slug="grain_yield",
                scenario=scenario,
                target_environment=(
                    str(row["target_label"]) if scenario == "ENV" else "external2022"
                ),
                historical_path="traits/GY/historical.csv",
                external_path="traits/GY/external_g_and_e.csv",
                split_path=split_rel,
                train=train,
                validation=validation,
                test_n=test_n,
            )
        )
        run_id += 1
    audit["traits"]["GY"] = {
        "historical_rows": len(gy_hist),
        "external_g_and_e_rows": len(gy_external),
    }

    # PH/FT/GTW/GM use the extension task identities, with environments joined
    # later from the shared 34-column lookup instead of the omitted wide master.
    extension_manifest = pd.read_csv(
        four_root / "data/manifests/task_manifest.csv", low_memory=False
    )
    extension_manifest = extension_manifest.loc[
        extension_manifest["scenario"].isin(["ENV", "G_AND_E_strict"])
        & extension_manifest["available"].astype(bool)
    ].copy()
    if len(extension_manifest) != 44:
        raise ValueError(f"Extension task count is {len(extension_manifest)}, expected 44")

    for trait in TRAIT_ORDER[1:]:
        slug = EXTENSION_TRAITS[trait]
        trait_rows = extension_manifest.loc[extension_manifest["trait"].eq(trait)].copy()
        if len(trait_rows) != 11:
            raise ValueError(f"{trait} task count is {len(trait_rows)}, expected 11")
        historical_source = four_root / f"data/masters/{slug}/historical_master.csv"
        historical_raw = pd.read_csv(
            historical_source,
            usecols=["source_row_id", "Hybrid", "Env", "target"],
            low_memory=False,
        )
        historical = canonical_records(
            historical_raw,
            label=f"{trait} historical",
            target_column="target",
            genotype_lookup=train_lookup,
        )
        validate_envs(historical, historical_env, f"{trait} historical")

        g_and_e_row = trait_rows.loc[trait_rows["scenario"].eq("G_AND_E_strict")].iloc[0]
        g_and_e_test_source = four_root / str(g_and_e_row["test_file"])
        external_raw = pd.read_csv(
            g_and_e_test_source,
            usecols=["source_row_id", "Hybrid", "Env", "target"],
            low_memory=False,
        )
        external = canonical_records(
            external_raw,
            label=f"{trait} strict external",
            target_column="target",
            genotype_lookup=test_lookup,
        )
        validate_envs(external, external_env, f"{trait} strict external")

        trait_dir = traits_dir / trait
        trait_dir.mkdir()
        historical.to_csv(trait_dir / "historical.csv", index=False)
        external.to_csv(trait_dir / "external_g_and_e.csv", index=False)

        def sort_key(row: pd.Series) -> tuple[int, int]:
            scenario_rank = 0 if row["scenario"] == "ENV" else 1
            cluster = str(row["cluster_id"])
            cluster_rank = int(cluster.rsplit("_", 1)[-1]) if cluster.startswith("cluster_") else 99
            return scenario_rank, cluster_rank

        ordered = sorted(
            [row for _, row in trait_rows.iterrows()], key=sort_key
        )
        for row in ordered:
            source_scenario = str(row["scenario"])
            scenario = "ENV" if source_scenario == "ENV" else "G_AND_E"
            split = pd.read_csv(
                four_root / str(row["scenario_split_file"]), low_memory=False
            )
            train, validation, test = split_indices(
                split,
                historical,
                scenario=scenario,
                label=str(row["task_id"]),
            )
            compare_expected(
                four_root / str(row["validation_file"]),
                historical,
                validation,
                f"{row['task_id']} validation",
            )
            if scenario == "ENV":
                assert test is not None
                compare_expected(
                    four_root / str(row["test_file"]),
                    historical,
                    test,
                    f"{row['task_id']} test",
                )
                test_n = len(test)
                target_environment = str(row["cluster_id"])
            else:
                expected_external = pd.read_csv(
                    four_root / str(row["test_file"]),
                    usecols=["source_row_id", "Hybrid", "Env", "target"],
                    low_memory=False,
                )
                if len(expected_external) != len(external):
                    raise ValueError(f"{row['task_id']} external row count mismatch")
                test_n = len(external)
                target_environment = "external2022"

            split_rel = f"splits/run_{run_id:02d}.npz"
            save_split(output_root / split_rel, train, validation, test)
            tasks.append(
                task_row(
                    run_id=run_id,
                    source_task_id=str(row["task_id"]),
                    trait=trait,
                    trait_slug=slug,
                    scenario=scenario,
                    target_environment=target_environment,
                    historical_path=f"traits/{trait}/historical.csv",
                    external_path=f"traits/{trait}/external_g_and_e.csv",
                    split_path=split_rel,
                    train=train,
                    validation=validation,
                    test_n=test_n,
                )
            )
            run_id += 1
        audit["traits"][trait] = {
            "historical_rows": len(historical),
            "external_g_and_e_rows": len(external),
        }

    manifest = pd.DataFrame(tasks)
    counts = manifest.groupby(["trait", "scenario"]).size().to_dict()
    expected_counts = {
        (trait, scenario): 10 if scenario == "ENV" else 1
        for trait in TRAIT_ORDER
        for scenario in ("ENV", "G_AND_E")
    }
    if len(manifest) != 55 or counts != expected_counts:
        raise ValueError(f"55-task contract failed: {counts}")
    if manifest["run_id"].tolist() != list(range(55)):
        raise ValueError("run_id is not contiguous 0..54")
    manifest.to_csv(output_root / "run_manifest_55.csv", index=False)

    # Cross-task leakage and shape checks.
    for row in tasks:
        split = np.load(output_root / str(row["split_npz"]))
        historical = pd.read_csv(output_root / str(row["historical_path"]), low_memory=False)
        train = split["train_idx"]
        validation = split["validation_idx"]
        if set(train).intersection(set(validation)):
            raise ValueError(f"run {row['run_id']} train/validation overlap")
        if row["scenario"] == "ENV":
            test = split["test_idx"]
            if set(train).intersection(set(test)) or set(validation).intersection(set(test)):
                raise ValueError(f"run {row['run_id']} ENV partition overlap")
            train_env = set(historical.iloc[train]["Env"])
            validation_env = set(historical.iloc[validation]["Env"])
            test_env = set(historical.iloc[test]["Env"])
            if train_env.intersection(test_env) or validation_env.intersection(test_env):
                raise ValueError(f"run {row['run_id']} ENV environment leakage")
        else:
            external = pd.read_csv(output_root / str(row["external_test_path"]), low_memory=False)
            if set(historical.iloc[train]["Hybrid"]).intersection(set(external["Hybrid"])):
                raise ValueError(f"run {row['run_id']} G_AND_E hybrid leakage")
            if set(historical.iloc[train]["Env"]).intersection(set(external["Env"])):
                raise ValueError(f"run {row['run_id']} G_AND_E environment leakage")

    produced = sorted(path for path in output_root.rglob("*") if path.is_file())
    audit.update(
        {
            "status": "PASS",
            "dataset": "G2F",
            "seed": 3407,
            "source_snps": 427478,
            "selected_snps": 16815,
            "task_count": 55,
            "env_tasks": 50,
            "g_and_e_tasks": 5,
            "environment_features": 34,
            "environment_contract": definition["definition_version"],
            "target_scale_at_training": "task-training-only standardized",
            "official_architecture_modified": False,
            "source_sha256": {
                "ld_panel_identity": sha256(ld_root / "PANEL_IDENTITY.json"),
                "gy_portable_manifest": sha256(gy_root / "portable_task_manifest.csv"),
                "four_trait_manifest": sha256(
                    four_root / "data/manifests/task_manifest.csv"
                ),
            },
            "notes": [
                "ENV uses frozen historical train/inner-validation/target-test membership.",
                "G_AND_E uses frozen historical inner split and strict external 2022 test rows.",
                "Environment imputation/scaling is fitted per task on training records only.",
                "No EMMAX weights, V21 priors, dominance or heterozygosity branches are used.",
            ],
        }
    )
    (output_root / "PREPARATION_REPORT.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    produced = sorted(path for path in output_root.rglob("*") if path.is_file())
    inventory = pd.DataFrame(
        [
            {
                "path": path.relative_to(output_root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in produced
            if path.name != "FILE_INVENTORY_SHA256.csv"
        ]
    )
    inventory.to_csv(output_root / "FILE_INVENTORY_SHA256.csv", index=False)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
