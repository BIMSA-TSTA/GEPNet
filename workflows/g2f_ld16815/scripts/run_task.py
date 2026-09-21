#!/usr/bin/env python3
"""Run one restart-safe full-GEPNet task on the exact GE-BiFormer LD16815 panel."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from g2f_common import extension_gwas_row, metric_values, resolve_under
from protocol import BATCH_SIZE, EPOCHS, NUM_WORKERS, PATIENCE, SELECTED_SNPS, SEED


def one(frame: pd.DataFrame, column: str, value: object) -> pd.Series:
    selected = frame.loc[frame[column].astype(str).eq(str(value))]
    if len(selected) != 1:
        raise ValueError(f"{column}={value} resolved to {len(selected)} rows")
    return selected.iloc[0]


def run(command: list[object]) -> None:
    print("COMMAND=" + " ".join(shlex.quote(str(value)) for value in command), flush=True)
    subprocess.run([str(value) for value in command], cwd=ROOT, check=True)


def runtime_external(five_trait_root: Path, task: pd.Series, destination: Path) -> Path:
    expected = pd.read_csv(resolve_under(five_trait_root, task["test_file"]), low_memory=False)
    master = pd.read_csv(
        resolve_under(five_trait_root, task["external_master_path"]), low_memory=False
    )
    identifiers = expected.source_row_id.astype(str).tolist()
    lookup = master.assign(
        source_row_id=master.source_row_id.astype(str)
    ).set_index("source_row_id", drop=False)
    output = lookup.loc[identifiers].reset_index(drop=True)
    path = destination / "_runtime_inputs/external_test_model_input.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)
    return path


def yield_expected(task: pd.Series, split_name: str) -> pd.DataFrame:
    master = pd.read_csv(Path(task["historical_train_csv"]), low_memory=False).reset_index(drop=True)
    split = pd.read_csv(Path(task["split_csv"]), low_memory=False).reset_index(drop=True)
    scenario = str(task.scenario)
    if split_name == "validation":
        if scenario == "environment_holdout":
            indices = np.flatnonzero(split["split"].eq("inner_validation"))
        else:
            indices = np.flatnonzero(pd.to_numeric(split.fold).to_numpy(int) == 1)
        frame = master.iloc[indices].reset_index(drop=True)
    elif scenario == "environment_holdout":
        indices = np.flatnonzero(split["split"].eq("target_test"))
        frame = master.iloc[indices].reset_index(drop=True)
    else:
        frame = pd.read_csv(Path(task["test_csv"]), low_memory=False).reset_index(drop=True)
    return pd.DataFrame(
        {
            "source_row_id": [
                f"GY::{int(task.task_id)}::{split_name}::{index}"
                for index in range(len(frame))
            ],
            "Hybrid": frame.Hybrid.astype(str),
            "Env": frame.Env.astype(str),
            "target": pd.to_numeric(frame.Yield_Mg_ha, errors="raise").astype(float),
        }
    )


def canonical_predictions(
    raw_path: Path,
    expected: pd.DataFrame,
    task: pd.Series,
    split_name: str,
    output_path: Path,
) -> pd.DataFrame:
    raw = pd.read_csv(raw_path, low_memory=False)
    expected = expected.reset_index(drop=True)
    if len(raw) != len(expected):
        raise ValueError(f"Prediction row mismatch: raw={len(raw)}, expected={len(expected)}")
    for column in ("Hybrid", "Env"):
        if raw[column].astype(str).tolist() != expected[column].astype(str).tolist():
            raise ValueError(f"{column} prediction identity mismatch")
    prediction_column = next(
        (
            column
            for column in ("predicted_Yield_Mg_ha", "prediction")
            if column in raw.columns
        ),
        None,
    )
    if prediction_column is None:
        raise KeyError("Prediction column is missing")
    prediction = pd.to_numeric(raw[prediction_column], errors="raise").to_numpy(float)
    observed = pd.to_numeric(expected.target, errors="raise").to_numpy(float)
    if not np.isfinite(prediction).all() or not np.isfinite(observed).all():
        raise FloatingPointError("Prediction output contains NaN/Inf")
    output = pd.DataFrame(
        {
            "source_row_id": expected.source_row_id.astype(str),
            "Hybrid": expected.Hybrid.astype(str),
            "Env": expected.Env.astype(str),
            "trait": str(task.trait),
            "scenario": str(task.scenario),
            "target_environment": str(task.target_environment),
            "observed": observed,
            "predicted": prediction,
            "split": split_name,
            "run_id": int(task.run_id),
            "seed": SEED,
        }
    )
    output.to_csv(output_path, index=False)
    return output


def macro_pcc(frame: pd.DataFrame, minimum: int = 3) -> float:
    values = []
    for _, group in frame.groupby("Env", sort=False):
        if len(group) < minimum:
            continue
        value = metric_values(group.observed, group.predicted)["pcc"]
        if math.isfinite(float(value)):
            values.append(float(value))
    if values:
        return float(np.mean(values))
    return float(metric_values(frame.observed, frame.predicted)["pcc"])


def split_metrics(frame: pd.DataFrame) -> dict:
    values = metric_values(frame.observed, frame.predicted)
    result = {
        "n": int(values["n"]),
        "pearson": float(values["pcc"]),
        "macro_pcc": macro_pcc(frame),
        "rmse": float(values["rmse"]),
        "mae": float(values["mae"]),
        "r2": float(values["r2"]),
    }
    if not all(math.isfinite(value) for key, value in result.items() if key != "n"):
        raise FloatingPointError(f"Non-finite metrics: {result}")
    return result


def valid_complete(path: Path) -> bool:
    metrics_path = path / "run_metrics.json"
    if not metrics_path.is_file() or not (path / "COMPLETE").is_file():
        return False
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        return bool(
            payload.get("status") == "COMPLETE"
            and payload.get("n_snps") == SELECTED_SNPS
            and payload.get("same_panel_as_ge_biformer") is True
            and payload.get("model_mode") == "FULL"
            and payload.get("seed") == SEED
            and all(
                math.isfinite(float(payload["split_metrics"]["test"][key]))
                for key in ("pearson", "macro_pcc", "rmse", "mae", "r2")
            )
        )
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--task-map", type=Path, required=True)
    parser.add_argument("--five-trait-root", type=Path, required=True)
    parser.add_argument("--g2f-full-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--loss-lambda",
        type=float,
        default=0.75,
        choices=[0.50, 0.60, 0.70, 0.75, 0.80, 0.90],
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-checkpoint", action="store_true")
    args = parser.parse_args()

    task_map = pd.read_csv(args.task_map, dtype={"source_task_id": str}, low_memory=False)
    task = one(task_map, "run_id", args.run_id)
    five_trait_root = args.five_trait_root.resolve()
    g2f_full_root = args.g2f_full_root.resolve()
    control = args.control_root.resolve() / "control"
    snp_root = control / "ld16815_snp_runtime"
    prior_root = control / "ld16815_priors" / f"run_{args.run_id:03d}"
    destination = args.output_root.resolve() / "runs" / str(task.output_key) / "seed3407"

    if valid_complete(destination) and not args.force:
        print(f"SKIP_COMPLETE={destination}")
        return
    if destination.exists() and any(destination.iterdir()):
        if not args.force:
            raise FileExistsError(f"Partial or invalid output exists: {destination}")
        backup = destination.with_name(
            destination.name + f".superseded.{time.strftime('%Y%m%d_%H%M%S')}"
        )
        destination.rename(backup)
    raw = destination / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    if str(task.scope) == "yield":
        manifest = pd.read_csv(
            g2f_full_root / "yield_control/exgep_environment_holdout_joint_holdout_final2022_task_manifest.csv",
            low_memory=False,
        )
        source_task = one(manifest, "task_id", task.source_task_id)
        train = Path(source_task.historical_train_csv)
        test = Path(source_task.test_csv)
        split = Path(source_task.split_csv)
        expected_validation = yield_expected(source_task, "validation")
        expected_test = yield_expected(source_task, "test")
        target_environment = (
            str(source_task.target_label) if str(source_task.scenario) == "environment_holdout" else None
        )
    else:
        manifest = pd.read_csv(
            five_trait_root / "data/manifests/task_manifest.csv", low_memory=False
        )
        source_task = one(manifest, "task_id", task.source_task_id)
        train = resolve_under(five_trait_root, source_task["historical_master_path"])
        split = resolve_under(five_trait_root, source_task["scenario_split_file"])
        if str(source_task.scenario) == "environment_holdout":
            test = resolve_under(five_trait_root, source_task["external_master_path"])
        else:
            test = runtime_external(five_trait_root, source_task, raw)
        expected_validation = pd.read_csv(
            resolve_under(five_trait_root, source_task["validation_file"]), low_memory=False
        )
        expected_test = pd.read_csv(
            resolve_under(five_trait_root, source_task["test_file"]), low_memory=False
        )
        target_environment = (
            str(source_task.cluster_id) if str(source_task.scenario) == "environment_holdout" else None
        )

    required = (
        train,
        test,
        split,
        prior_root / "g_weight.npy",
        prior_root / "gxe_weight.npy",
        snp_root / "gwas_snp_index.csv",
    )
    missing = [str(path) for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Required inputs are missing: {missing}")

    epochs = 2 if args.smoke else EPOCHS
    patience = 1 if args.smoke else PATIENCE
    workers = 2 if args.smoke else NUM_WORKERS
    command: list[object] = [
        sys.executable,
        "-u",
        ROOT / "src/train_ld_panel.py",
        "--train-csv",
        train,
        "--snp-root",
        snp_root,
        "--scenario",
        str(task.scenario).lower(),
        "--fold-id",
        "1",
        "--split-csv",
        split,
        "--test-csv",
        test,
        "--g-weight-path",
        prior_root / "g_weight.npy",
        "--gxe-weight-path",
        prior_root / "gxe_weight.npy",
        "--gwas-snp-index",
        snp_root / "gwas_snp_index.csv",
        "--output-dir",
        raw,
        "--seed",
        str(SEED),
        "--epochs",
        str(epochs),
        "--patience",
        str(patience),
        "--batch-size",
        str(BATCH_SIZE),
        "--num-workers",
        str(workers),
        "--architecture-mode",
        "full",
        "--pcc-loss-weight",
        str(2 * args.loss_lambda),
        "--global-mse-weight",
        str(2 * (1 - args.loss_lambda)),
    ]
    if target_environment is not None:
        command.extend(("--target-env", target_environment))

    print(
        json.dumps(
            {
                "status": "RUNNING",
                "run_id": int(task.run_id),
                "trait": str(task.trait),
                "scenario": str(task.scenario),
                "target_environment": str(task.target_environment),
                "model": "GEPNet-FULL-G2F-LD16815",
                "n_snps": SELECTED_SNPS,
                "same_panel_as_ge_biformer": True,
                "smoke": bool(args.smoke),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    started = time.perf_counter()
    run(command)

    validation_raw = next(
        (
            raw / filename
            for filename in (
                "predictions_validation_best_macro_pcc.csv",
                "predictions_validation.csv",
                "predictions_validation_best_rmse.csv",
            )
            if (raw / filename).is_file()
        ),
        None,
    )
    test_raw = next(
        (
            raw / filename
            for filename in (
                "predictions_test_best_macro_pcc.csv",
                "predictions_test.csv",
            )
            if (raw / filename).is_file()
        ),
        None,
    )
    if validation_raw is None or test_raw is None:
        raise FileNotFoundError("Best-MacroPCC validation/test predictions are missing")

    validation = canonical_predictions(
        validation_raw,
        expected_validation,
        task,
        "validation",
        destination / "predictions_validation.csv",
    )
    test_frame = canonical_predictions(
        test_raw,
        expected_test,
        task,
        "test",
        destination / "predictions_test.csv",
    )
    trainer_metrics_path = raw / "metrics.json"
    if not trainer_metrics_path.is_file():
        raise FileNotFoundError("GEPNet trainer metrics.json is missing")
    trainer_metrics = json.loads(trainer_metrics_path.read_text(encoding="utf-8"))
    trainer_contract = {
        "n_snps": trainer_metrics.get("n_snps") == SELECTED_SNPS,
        "model_mode": trainer_metrics.get("model_mode") == "FULL",
        "same_panel": trainer_metrics.get("same_panel_as_ge_biformer") is True,
        "selected_snps": trainer_metrics.get("selected_snps") == SELECTED_SNPS,
    }
    if not all(trainer_contract.values()):
        raise RuntimeError(f"GEPNet trainer contract failed: {trainer_contract}")
    shutil.copy2(trainer_metrics_path, destination / "trainer_metrics.json")
    history_source = next(
        (path for path in raw.glob("*.csv") if "history" in path.name.lower()), None
    )
    if history_source is not None:
        shutil.copy2(history_source, destination / "training_history.csv")

    checkpoints = list(raw.rglob("*.pt"))
    checkpoint_bytes = sum(path.stat().st_size for path in checkpoints)
    if not args.keep_checkpoint:
        for checkpoint in checkpoints:
            checkpoint.unlink()

    metrics = {
        "status": "COMPLETE",
        "dataset": "G2F",
        "model": "GEPNet-FULL-G2F-LD16815",
        "model_mode": "FULL",
        "architecture_ablated": False,
        "run_id": int(task.run_id),
        "source_task_id": str(task.source_task_id),
        "trait": str(task.trait),
        "scenario": str(task.scenario),
        "target_environment": str(task.target_environment),
        "output_key": str(task.output_key),
        "seed": SEED,
        "source_snps": 427478,
        "n_snps": SELECTED_SNPS,
        "same_panel_as_ge_biformer": True,
        "panel_csv_sha256": "65cde8f9b2d39932ddb5f3f3f3e943aebc2a020f0d0aa588cf4ec682bc3ff00a",
        "full_gepnet_retrained": True,
        "G_branch": True,
        "GxE_branch": True,
        "dominance_branch": True,
        "heterozygosity_branch": True,
        "environment_head": True,
        "batch_size": BATCH_SIZE,
        "max_epochs": epochs,
        "early_patience": patience,
        "loss_lambda": args.loss_lambda,
        "pcc_loss_weight": 2 * args.loss_lambda,
        "mse_loss_weight": 2 * (1 - args.loss_lambda),
        "checkpoint_selection": "maximum validation MacroPCC",
        "best_epoch": int(trainer_metrics["best_epoch"]),
        "best_validation_macro_pcc": float(
            trainer_metrics["best_validation_macro_pcc"]
        ),
        "checkpoint_retained": bool(args.keep_checkpoint),
        "checkpoint_size_bytes_before_cleanup": checkpoint_bytes,
        "split_metrics": {
            "validation": split_metrics(validation),
            "test": split_metrics(test_frame),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "smoke": bool(args.smoke),
        "finite_contract": {
            "predictions": True,
            "targets": True,
            "validation_metrics": True,
            "test_metrics": True,
            "trainer_contract": True,
        },
    }
    temporary = destination / f".run_metrics.json.tmp.{os.getpid()}"
    temporary.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, destination / "run_metrics.json")
    (destination / "COMPLETE").write_text("COMPLETE\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"TASK_COMPLETE={destination}", flush=True)


if __name__ == "__main__":
    main()
