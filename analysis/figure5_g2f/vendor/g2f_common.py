# vendored from v15_pcc3_component_ablation_fip_g2f_environment_holdout_joint_holdout_seed3407 (Fig5: D enabled)
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 3407
TRAIT_ORDER = {"GY": 0, "PH": 1, "FT": 2, "GTW": 3, "GM": 4}
TRAITS = ["GY", "PH", "FT", "GTW", "GM"]
MODEL_ORDER = ["LightGBM", "XGBoost", "RF", "HistGBDT", "EXGEP-style", "GEFormer", "V15"]
BASE_MODELS = ["LightGBM", "XGBoost", "RF", "HistGBDT"]

SERVER_ROOT = Path("/home/dcyang/g+e")
YIELD_CONTROL_CANDIDATES = [
    SERVER_ROOT / "GE_model_three_model_comparison/outputs/paper109/exgep_three_models_environment_holdout_joint_holdout_final2022_latest_seed3407",
    SERVER_ROOT / "GE_model_three_model_comparison/outputs/paper109/exgep_three_models_environment_holdout_joint_holdout_final2022_latest",
]
SNP_ROOT_CANDIDATES = [
    SERVER_ROOT / "GE_model_three_model_comparison/data/processed/snp_all",
    SERVER_ROOT / "data/processed/snp_all",
]


def truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_under(root: Path, value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (root / path).resolve()


def normalize_scenario(value: object) -> str:
    value = str(value)
    if value == "environment_holdout":
        return "environment_holdout"
    if value in {"joint_holdout", "joint_holdout_strict"}:
        return "joint_holdout"
    return value


def cluster_number(value: object) -> int:
    match = re.search(r"(\d+)$", str(value))
    return int(match.group(1)) if match else 999


def discover_yield_control(explicit: Path | None = None) -> Path:
    candidates = [explicit.resolve()] if explicit is not None else YIELD_CONTROL_CANDIDATES
    for root in candidates:
        if (root / "exgep_environment_holdout_joint_holdout_final2022_task_manifest.csv").is_file():
            return root
    rendered = "\n".join(str(x) for x in candidates)
    raise FileNotFoundError(
        "Could not locate the prepared Yield GY control root. Expected an "
        "exgep_environment_holdout_joint_holdout_final2022_task_manifest.csv under one of:\n" + rendered
    )


def discover_snp_root() -> Path:
    required = [
        "hybrid_snp_train_index.csv",
        "hybrid_snp_test_index.csv",
        "hybrid_snp_train.memmap",
        "hybrid_snp_test.memmap",
        "snp_all_meta.json",
        "full_snp_train_mean.npy",
        "full_snp_train_std.npy",
        "full_snp_train_median.npy",
        "snp_info.csv",
    ]
    for root in SNP_ROOT_CANDIDATES:
        if all((root / name).is_file() for name in required):
            return root
    raise FileNotFoundError(
        "Could not locate the server SNP resource root. Checked: "
        + ", ".join(str(x) for x in SNP_ROOT_CANDIDATES)
    )


def build_task_map(five_trait_root: Path, yield_control: Path) -> pd.DataFrame:
    five_trait_root = five_trait_root.resolve()
    yield_control = yield_control.resolve()
    rows: list[dict[str, Any]] = []

    # GY: use the already frozen Yield environment_holdout/joint_holdout task identities, excluding Final2022.
    yield_manifest = pd.read_csv(
        yield_control / "exgep_environment_holdout_joint_holdout_final2022_task_manifest.csv", low_memory=False
    )
    yield_selected = yield_manifest.loc[
        yield_manifest["scenario"].astype(str).isin(["environment_holdout", "joint_holdout"])
    ].copy()
    if len(yield_selected) != 11:
        raise ValueError(f"GY expected 10 environment_holdout + 1 joint_holdout = 11 tasks, got {len(yield_selected)}")
    if set(yield_selected["scenario"].astype(str)) != {"environment_holdout", "joint_holdout"}:
        raise ValueError("GY scenario set is not exactly environment_holdout/joint_holdout")
    yield_selected = yield_selected.sort_values("task_id")
    for _, row in yield_selected.iterrows():
        scenario = normalize_scenario(row["scenario"])
        rows.append(
            {
                "trait": "GY",
                "trait_slug": "grain_yield",
                "scenario": scenario,
                "scope": "yield",
                "source_task_id": str(int(row["task_id"])),
                "task_label": str(row["task_label"]),
                "cluster_id": str(row.get("target_label", "")) if scenario == "environment_holdout" else "external_joint_holdout",
                "output_key": str(row["output_key"]),
            }
        )

    # PH/FT/GTW/GM: use the completed five-trait package identities, excluding Final2022.
    task_manifest = pd.read_csv(
        five_trait_root / "data/manifests/task_manifest.csv", low_memory=False
    )
    selected = task_manifest.loc[
        task_manifest["scenario"].astype(str).isin(["environment_holdout", "joint_holdout_strict"])
        & task_manifest["available"].map(truthy)
    ].copy()
    observed_traits = set(selected["trait"].astype(str))
    if observed_traits != {"PH", "FT", "GTW", "GM"}:
        raise ValueError(f"Extension traits are not PH/FT/GTW/GM: {sorted(observed_traits)}")
    if len(selected) != 44:
        raise ValueError(f"Extension expected 4 x (10 environment_holdout + 1 joint_holdout) = 44 tasks, got {len(selected)}")
    selected["_trait_order"] = selected["trait"].map(TRAIT_ORDER)
    selected["_scenario_order"] = selected["scenario"].map({"environment_holdout": 0, "joint_holdout_strict": 1})
    selected["_cluster_order"] = selected["cluster_id"].map(cluster_number)
    selected = selected.sort_values(
        ["_trait_order", "_scenario_order", "_cluster_order", "task_id"]
    )
    for _, row in selected.iterrows():
        rows.append(
            {
                "trait": str(row["trait"]),
                "trait_slug": str(row["trait_slug"]),
                "scenario": normalize_scenario(row["scenario"]),
                "scope": "extension",
                "source_task_id": str(row["task_id"]),
                "task_label": str(row["task_label"]),
                "cluster_id": str(row["cluster_id"]),
                "output_key": str(row["output_key"]),
            }
        )

    result = pd.DataFrame(rows)
    result.insert(0, "global_index", np.arange(len(result), dtype=int))
    expected_counts = {
        (trait, scenario): (10 if scenario == "environment_holdout" else 1)
        for trait in TRAITS
        for scenario in ("environment_holdout", "joint_holdout")
    }
    observed_counts = result.groupby(["trait", "scenario"]).size().to_dict()
    if len(result) != 55 or observed_counts != expected_counts:
        raise ValueError(
            f"55-task benchmark cardinality mismatch. observed={observed_counts}, expected={expected_counts}"
        )
    if result["scenario"].astype(str).str.contains("Final", case=False).any():
        raise ValueError("Final2022 leaked into the environment_holdout/joint_holdout benchmark task map")
    return result


def select_global(task_map: pd.DataFrame, index: int) -> pd.Series:
    rows = task_map.loc[pd.to_numeric(task_map["global_index"], errors="raise").eq(index)]
    if len(rows) != 1:
        raise ValueError(f"global_index={index} resolved to {len(rows)} rows")
    return rows.iloc[0]


def extension_model_row(five_trait_root: Path, task_id: str, model: str) -> pd.Series:
    manifest = pd.read_csv(
        five_trait_root / "data/manifests/model_task_manifest.csv", low_memory=False
    )
    rows = manifest.loc[
        manifest["task_id"].astype(str).eq(str(task_id))
        & manifest["model"].astype(str).eq(model)
        & manifest["available"].map(truthy)
    ]
    if len(rows) != 1:
        raise ValueError(f"extension model route {task_id}/{model} resolved to {len(rows)} rows")
    return rows.iloc[0]


def extension_gwas_row(five_trait_root: Path, task_row: pd.Series) -> pd.Series:
    manifest = pd.read_csv(
        five_trait_root / "data/manifests/gwas_task_manifest.csv", low_memory=False
    )
    slug = str(task_row["trait_slug"])
    if str(task_row["scenario"]) == "environment_holdout":
        group_id = f"{slug}__{task_row['cluster_id']}"
    else:
        group_id = f"{slug}__external_shared"
    rows = manifest.loc[
        manifest["trait_slug"].astype(str).eq(slug)
        & manifest["shared_training_group_id"].astype(str).eq(group_id)
        & manifest["available"].map(truthy)
    ]
    if len(rows) != 1:
        raise ValueError(f"extension GWAS route {group_id} resolved to {len(rows)} rows")
    return rows.iloc[0]


def metric_values(y: object, prediction: object) -> dict[str, float | int]:
    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    valid = np.isfinite(y) & np.isfinite(prediction)
    y = y[valid]
    prediction = prediction[valid]
    result: dict[str, float | int] = {
        "n": int(len(y)),
        "pcc": np.nan,
        "ccc": np.nan,
        "rmse": np.nan,
        "mae": np.nan,
        "r2": np.nan,
    }
    if len(y) == 0:
        return result
    error = prediction - y
    result["rmse"] = float(np.sqrt(np.mean(error * error)))
    result["mae"] = float(np.mean(np.abs(error)))
    if len(y) > 1:
        var_y = float(np.var(y, ddof=0))
        var_p = float(np.var(prediction, ddof=0))
        covariance = float(np.mean((y - y.mean()) * (prediction - prediction.mean())))
        if var_y > 0 and var_p > 0:
            result["pcc"] = float(covariance / np.sqrt(var_y * var_p))
        denominator = var_y + var_p + float((y.mean() - prediction.mean()) ** 2)
        if denominator > 0:
            result["ccc"] = float(2.0 * covariance / denominator)
        ss_total = float(np.sum((y - y.mean()) ** 2))
        if ss_total > 0:
            result["r2"] = float(1.0 - np.sum((y - prediction) ** 2) / ss_total)
    return result
