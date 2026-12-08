#!/usr/bin/env python3
"""Run one GEFormer-inspired or EXGEP-style ENV/G_AND_E/Final2022 task."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HYBRID = "Hybrid"
ENV = "Env"
TARGET = "Yield_Mg_ha"
SEED = 3407

MODEL_CONFIG = {
    "geformer": {
        "name": "GEFormer-inspired-tok1024",
        "slug": "geformer_inspired_tok1024_lr1e4_wd5e4",
    },
    "exgep": {
        "name": "EXGEP-style-Fixed-PC764",
        "slug": "exgep_style_fixed_pc764",
    },
}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def historical_split_indices(task: pd.Series, master: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    split_path = Path(task["split_csv"])
    split = pd.read_csv(split_path, low_memory=False)
    if task["scenario"] == "ENV":
        required = {"row_index", ENV, HYBRID, "split", "target_env", "environment_cluster"}
        missing = required - set(split.columns)
        if missing:
            raise ValueError(f"{split_path}: missing {sorted(missing)}")
        split = split.sort_values("row_index").reset_index(drop=True)
        if len(split) != len(master):
            raise ValueError(f"{split_path}: row count differs from historical master")
        if not np.array_equal(split[ENV].astype(str).to_numpy(), master[ENV].astype(str).to_numpy()):
            raise ValueError(f"{split_path}: Env row identity mismatch")
        if not np.array_equal(split[HYBRID].astype(str).to_numpy(), master[HYBRID].astype(str).to_numpy()):
            raise ValueError(f"{split_path}: Hybrid row identity mismatch")
        train_idx = np.flatnonzero(split["split"].eq("train"))
        validation_idx = np.flatnonzero(split["split"].eq("inner_validation"))
        test_idx = np.flatnonzero(split["split"].eq("target_test"))
        if set(split["target_env"].astype(str)) != {str(task["target_label"])}:
            raise ValueError(f"{split_path}: target_env does not match manifest")
        labels = split["environment_cluster"].astype(str)
        target_label = str(task["target_label"])
        if target_label in set(labels.iloc[train_idx]) or target_label in set(labels.iloc[validation_idx]):
            raise RuntimeError(f"{split_path}: target cluster leaked into development partitions")
        if set(labels.iloc[test_idx]) != {target_label}:
            raise RuntimeError(f"{split_path}: target_test does not equal target cluster")
        return train_idx, validation_idx, test_idx
    required = {"fold"}
    missing = required - set(split.columns)
    if missing or len(split) != len(master):
        raise ValueError(f"{split_path}: invalid G_AND_E historical inner split")
    folds = pd.to_numeric(split["fold"], errors="raise").to_numpy(int)
    train_idx = np.flatnonzero(folds != 1)
    validation_idx = np.flatnonzero(folds == 1)
    train_h = set(master.iloc[train_idx][HYBRID].astype(str))
    val_h = set(master.iloc[validation_idx][HYBRID].astype(str))
    if train_h & val_h:
        raise RuntimeError(f"{split_path}: G_AND_E inner Hybrid leakage")
    return train_idx, validation_idx, None


def validate_task(task: pd.Series, project: Path, model: str) -> dict[str, Any]:
    train_csv = Path(task["historical_train_csv"])
    test_csv = Path(task["test_csv"])
    split_csv = Path(task["split_csv"])
    for path in (train_csv, test_csv, split_csv):
        require_file(path)
    master = pd.read_csv(train_csv, low_memory=False)
    test = pd.read_csv(test_csv, low_memory=False)
    for frame, label in ((master, train_csv), (test, test_csv)):
        missing = {HYBRID, ENV, TARGET} - set(frame.columns)
        if missing:
            raise ValueError(f"{label}: missing {sorted(missing)}")
    train_idx, validation_idx, target_idx = historical_split_indices(task, master)
    unique_train_hybrids = int(master.iloc[train_idx][HYBRID].astype(str).nunique())
    if model == "exgep" and unique_train_hybrids <= 764:
        raise RuntimeError(
            f"Task {task['task_id']}: unique train hybrids={unique_train_hybrids}, PC764 is infeasible"
        )
    if task["scenario"] == "G_AND_E":
        historical_h = set(master[HYBRID].astype(str))
        historical_e = set(master[ENV].astype(str))
        test_h = set(test[HYBRID].astype(str))
        test_e = set(test[ENV].astype(str))
        if historical_h & test_h or historical_e & test_e:
            raise RuntimeError("G_AND_E strict test overlaps historical Hybrid or environment")
    return {
        "task_id": int(task["task_id"]),
        "scenario": str(task["scenario"]),
        "task_label": str(task["task_label"]),
        "train_rows": int(len(train_idx)),
        "validation_rows": int(len(validation_idx)),
        "target_rows": int(len(target_idx)) if target_idx is not None else int(len(test)),
        "unique_train_hybrids": unique_train_hybrids,
        "requested_exgep_pcs": 764,
        "project": str(project),
    }


def command_for_task(
    task: pd.Series,
    model: str,
    project: Path,
    output_dir: Path,
    seed: int,
) -> list[str]:
    python = Path(sys.executable)
    package_root = Path(__file__).resolve().parent
    snp = project / "data/processed/snp_all"
    if not snp.is_dir():
        fallback = project.parent / "data/processed/snp_all"
        if fallback.is_dir():
            snp = fallback
    train_csv = Path(task["historical_train_csv"])
    test_csv = Path(task["test_csv"])
    split_csv = Path(task["split_csv"])
    common = [
        "--train-csv", str(train_csv),
        "--test-csv", str(test_csv),
        "--snp-train-index", str(snp / "hybrid_snp_train_index.csv"),
        "--snp-test-index", str(snp / "hybrid_snp_test_index.csv"),
        "--snp-train-memmap", str(snp / "hybrid_snp_train.memmap"),
        "--snp-test-memmap", str(snp / "hybrid_snp_test.memmap"),
        "--snp-meta", str(snp / "snp_all_meta.json"),
        "--snp-mean", str(snp / "full_snp_train_mean.npy"),
        "--snp-std", str(snp / "full_snp_train_std.npy"),
        "--snp-median", str(snp / "full_snp_train_median.npy"),
        "--seed", str(seed),
        "--output-dir", str(output_dir),
    ]
    if task["scenario"] == "ENV":
        scenario = [
            "--setting", "external_2022",
            "--evaluation-scenario", "env_loeo",
            "--target-env", str(task["target_label"]),
            "--split-csv", str(split_csv),
            "--inner-val-split-name", "inner_validation",
            "--target-test-split-name", "target_test",
        ]
    else:
        scenario = [
            "--setting", "external_2022",
            "--evaluation-scenario", "random10fold",
            "--split-csv", str(split_csv),
            "--fold-id", "1",
            "--cv-folds", "2",
        ]
    if model == "geformer":
        script = package_root / "src/models/geformer_inspired.py"
        return [
            str(python), "-u", str(script),
            *common,
            *scenario,
            "--no-emmax-weight",
            "--n-snp-tokens", "1024",
            "--d-model", "128",
            "--depth", "2",
            "--dropout", "0.15",
            "--epochs", "80",
            "--patience", "15",
            "--batch-size", "128",
            "--lr", "0.0001",
            "--weight-decay", "0.0005",
            "--pcc-loss-weight", "0.0",
            "--num-workers", "2",
            "--device", "cuda",
            "--amp",
        ]
    script = package_root / "src/models/exgep_style.py"
    return [
        str(python), "-u", str(script),
        *common,
        *scenario,
        "--n-pcs", "764",
        "--pca-batch-size", "764",
        "--stack-folds", "5",
        "--n-jobs", "8",
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODEL_CONFIG), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--root", type=Path, default=Path("/home/dcyang/g+e"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--control-root", type=Path)
    parser.add_argument("--job-id")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.task_id < 0 or args.task_id > 11:
        raise ValueError("task-id must be 0..11")
    root = args.root.resolve()
    project = root / "GE_model_three_model_comparison"
    control_root = (
        args.control_root.resolve()
        if args.control_root
        else project / "outputs/paper109" / f"exgep_three_models_env_g_and_e_final2022_latest_seed{args.seed}"
    )
    manifest_path = control_root / "exgep_env_g_and_e_final2022_task_manifest.csv"
    require_file(manifest_path)
    manifest = pd.read_csv(manifest_path, low_memory=False)
    selected = manifest.loc[pd.to_numeric(manifest["task_id"], errors="raise").eq(args.task_id)]
    if len(selected) != 1:
        raise ValueError(f"Expected one manifest row for task {args.task_id}, got {len(selected)}")
    task = selected.iloc[0]
    audit = validate_task(task, project, args.model)
    job_id = args.job_id or os.environ.get("SLURM_JOB_ID", "manual")
    array_id = os.environ.get("SLURM_ARRAY_TASK_ID", str(args.task_id))
    model_info = MODEL_CONFIG[args.model]
    output_dir = (
        control_root
        / "outputs"
        / model_info["slug"]
        / str(task["output_key"])
        / f"seed{args.seed}"
    )
    command = command_for_task(task, args.model, project, output_dir, args.seed)
    print("=" * 120)
    print(f"Model:       {model_info['name']}")
    print(f"Task:        {args.task_id} / {task['scenario']} / {task['task_label']}")
    print(f"Output:      {output_dir}")
    print(f"Train Hybrids: {audit['unique_train_hybrids']}")
    print("Command:")
    print(" ".join(shlex.quote(part) for part in command))
    print("=" * 120, flush=True)
    if args.validate_only:
        print(json.dumps({"validation": "PASS", **audit}, indent=2, ensure_ascii=False))
        return
    metrics_path = output_dir / "metrics.json"
    prediction_path = output_dir / "predictions_test.csv"
    if metrics_path.is_file() and prediction_path.is_file() and not args.overwrite:
        print(f"[REUSE] Completed output already exists: {output_dir}")
        return
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        backup = output_dir.with_name(output_dir.name + f".partial_{time.strftime('%Y%m%d_%H%M%S')}")
        output_dir.rename(backup)
        print(f"Moved incomplete output to: {backup}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    subprocess.run(command, check=True)
    require_file(metrics_path)
    require_file(prediction_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if args.model == "exgep":
        actual = metrics.get("n_pcs")
        if actual is None or int(actual) != 764:
            raise RuntimeError(f"EXGEP actual n_pcs={actual}, expected 764")
    else:
        actual = metrics.get("n_snp_tokens")
        if actual is None or int(actual) != 1024:
            raise RuntimeError(f"GEFormer n_snp_tokens={actual}, expected 1024")
    predictions = pd.read_csv(prediction_path, low_memory=False)
    required = {HYBRID, ENV, TARGET, "predicted_Yield_Mg_ha"}
    missing = required - set(predictions.columns)
    if missing or predictions.empty:
        raise RuntimeError(f"Invalid predictions_test.csv; missing={sorted(missing)}, rows={len(predictions)}")
    metadata = {
        "model": model_info["name"],
        "model_slug": model_info["slug"],
        "task_id": int(args.task_id),
        "scenario": str(task["scenario"]),
        "task_label": str(task["task_label"]),
        "target_label": str(task["target_label"]),
        "seed": int(args.seed),
        "job_id": str(job_id),
        "array_task_id": str(array_id),
        "command": command,
        "task_audit": audit,
        "configuration": (
            {
                "n_snp_tokens": 1024,
                "d_model": 128,
                "depth": 2,
                "dropout": 0.15,
                "epochs": 80,
                "patience": 15,
                "batch_size": 128,
                "num_workers": 2,
                "learning_rate": 1e-4,
                "weight_decay": 5e-4,
                "emmax_weight_used": False,
            }
            if args.model == "geformer"
            else {
                "n_pcs_requested": 764,
                "n_pcs_actual": int(metrics["n_pcs"]),
                "pca": "train-only genotype dimension reduction as implemented by src/models/exgep_style.py",
                "base_models": [
                    "LightGBM",
                    "XGBoost",
                    "RandomForestRegressor",
                    "HistGradientBoostingRegressor",
                ],
                "stack_folds": 5,
                "meta_model": "RidgeCV",
            }
        ),
        "prediction_rows": int(len(predictions)),
        "prediction_environments": int(predictions[ENV].astype(str).nunique()),
        "elapsed_wrapper_seconds": time.time() - started,
    }
    write_json(output_dir / "run_metadata.json", metadata)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"[PASS] Completed: {output_dir}")


if __name__ == "__main__":
    main()
