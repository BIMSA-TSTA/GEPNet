#!/usr/bin/env python3
"""Validate the prepared same-panel GEPNet experiment without training a model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protocol import (
    BATCH_SIZE,
    ENVIRONMENT_HOLDOUT_TASKS,
    JOINT_HOLDOUT_TASKS,
    PANEL_CSV_SHA256,
    SELECTED_INDICES_SHA256,
    SELECTED_SNPS,
    TASKS,
    TEST_MEMMAP_SHA256,
    TRAIN_MEMMAP_SHA256,
    TRAITS,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    output_root = args.output_root.expanduser().resolve()
    control = output_root / "control"
    task_map_path = control / "task_map_55.csv"
    runtime = control / "ld16815_snp_runtime"
    prior_root = control / "ld16815_priors"
    prepare_report_path = control / "PREPARE_REPORT.json"

    checks: dict[str, bool] = {}
    details: dict[str, object] = {}
    checks["prepare_report_exists"] = prepare_report_path.is_file()
    checks["task_map_exists"] = task_map_path.is_file()
    if not all((prepare_report_path.is_file(), task_map_path.is_file())):
        raise FileNotFoundError("Run scripts/prepare.py before preflight")

    prepare_report = json.loads(prepare_report_path.read_text(encoding="utf-8"))
    checks["prepare_PASS"] = prepare_report.get("status") == "PASS"
    task_map = pd.read_csv(task_map_path, dtype={"source_task_id": str}, low_memory=False)
    checks["task_count_55"] = len(task_map) == TASKS
    checks["run_ids_0_54"] = task_map.run_id.astype(int).tolist() == list(range(TASKS))
    checks["five_traits"] = set(task_map.trait.astype(str)) == set(TRAITS)
    checks["environment_holdout_count_50"] = int(task_map.scenario.eq("environment_holdout").sum()) == ENVIRONMENT_HOLDOUT_TASKS
    checks["joint_holdout_count_5"] = int(task_map.scenario.eq("joint_holdout").sum()) == JOINT_HOLDOUT_TASKS
    checks["seed_3407"] = task_map.seed.astype(int).eq(3407).all()
    checks["output_keys_unique"] = task_map.output_key.astype(str).is_unique

    required_runtime = (
        "hybrid_snp_train_index.csv",
        "hybrid_snp_test_index.csv",
        "hybrid_snp_train.memmap",
        "hybrid_snp_test.memmap",
        "snp_all_meta.json",
        "full_snp_train_mean.npy",
        "full_snp_train_std.npy",
        "full_snp_train_median.npy",
        "selected_snp_indices.npy",
        "snp_info.csv",
        "gwas_snp_index.csv",
        "PANEL_IDENTITY.json",
    )
    missing_runtime = [name for name in required_runtime if not (runtime / name).is_file()]
    checks["runtime_complete"] = not missing_runtime
    details["missing_runtime_files"] = missing_runtime
    if not missing_runtime:
        meta = json.loads((runtime / "snp_all_meta.json").read_text(encoding="utf-8"))
        checks["runtime_n_snps_16815"] = int(meta["n_snps"]) == SELECTED_SNPS
        info = pd.read_csv(runtime / "snp_info.csv", low_memory=False)
        checks["runtime_snp_index_contiguous"] = (
            len(info) == SELECTED_SNPS
            and np.array_equal(
                pd.to_numeric(info.snp_index, errors="raise").to_numpy(np.int64),
                np.arange(SELECTED_SNPS, dtype=np.int64),
            )
        )
        ordered_info = info.reset_index(drop=True)
        checks["runtime_chromosomes_contiguous"] = all(
            int(group.index.max()) - int(group.index.min()) + 1 == len(group)
            for _, group in ordered_info.groupby(
                ordered_info["chrom"].astype(str), sort=False
            )
        )
        core = {
            "selected_snp_indices.npy": sha256(runtime / "selected_snp_indices.npy"),
            "hybrid_snp_train.memmap": sha256(runtime / "hybrid_snp_train.memmap"),
            "hybrid_snp_test.memmap": sha256(runtime / "hybrid_snp_test.memmap"),
        }
        checks["selected_indices_SHA256"] = core["selected_snp_indices.npy"] == SELECTED_INDICES_SHA256
        checks["train_memmap_SHA256"] = core["hybrid_snp_train.memmap"] == TRAIN_MEMMAP_SHA256
        checks["test_memmap_SHA256"] = core["hybrid_snp_test.memmap"] == TEST_MEMMAP_SHA256
        panel_identity = json.loads((runtime / "PANEL_IDENTITY.json").read_text(encoding="utf-8"))
        checks["panel_source_snp_info_SHA256"] = panel_identity.get("panel_csv_sha256") == PANEL_CSV_SHA256
        details["runtime_core_hashes"] = core
        for filename in (
            "full_snp_train_mean.npy",
            "full_snp_train_std.npy",
            "full_snp_train_median.npy",
        ):
            vector = np.load(runtime / filename).reshape(-1)
            checks[f"{filename}_finite"] = (
                vector.shape == (SELECTED_SNPS,) and np.isfinite(vector).all()
            )

    missing_priors = []
    invalid_priors = []
    for run_id in range(TASKS):
        directory = prior_root / f"run_{run_id:03d}"
        for filename in (
            "g_weight.npy",
            "gxe_weight.npy",
            "fast_emmax_manifest.json",
            "COMPLETE",
        ):
            path = directory / filename
            if not path.is_file():
                missing_priors.append(str(path))
                continue
            if filename.endswith(".npy"):
                array = np.load(path).reshape(-1)
                if array.shape != (SELECTED_SNPS,) or not np.isfinite(array).all():
                    invalid_priors.append(str(path))
            elif filename == "fast_emmax_manifest.json":
                try:
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                    subset = manifest["ld16815_subset"]
                    valid_manifest = bool(
                        isinstance(
                            manifest.get("task", {}).get("train_index_sha256"), str
                        )
                        and len(manifest["task"]["train_index_sha256"]) == 64
                        and subset.get("status") == "PASS"
                        and subset.get("source_snps") == 427478
                        and subset.get("selected_snps") == 16815
                        and subset.get("selected_indices_sha256")
                        == SELECTED_INDICES_SHA256
                        and subset.get("panel_csv_sha256") == PANEL_CSV_SHA256
                        and subset.get("test_phenotypes_used") is False
                        and subset.get("g_weight_sha256")
                        == sha256(directory / "g_weight.npy")
                        and subset.get("gxe_weight_sha256")
                        == sha256(directory / "gxe_weight.npy")
                    )
                    if not valid_manifest:
                        invalid_priors.append(str(path))
                except Exception:
                    invalid_priors.append(str(path))
    checks["all_55_prior_pairs_present"] = not missing_priors
    checks["all_prior_subsets_finite"] = not invalid_priors
    details["missing_prior_files"] = missing_priors
    details["invalid_prior_files"] = invalid_priors

    model_text = (ROOT / "src/model.py").read_text(encoding="utf-8")
    epoch_text = (ROOT / "src/training_epoch.py").read_text(encoding="utf-8")
    trainer_text = (ROOT / "vendor/g2f_trainer/train_with_external_weights.py").read_text(encoding="utf-8")
    checks["full_GEPNet_no_ablation"] = all(
        token in model_text
        for token in (
            "def remove_g(self): return False",
            "def remove_gxe(self): return False",
            "def remove_d(self): return False",
            "def remove_h(self): return False",
            "def remove_ca(self): return False",
            "def remove_env_head(self): return False",
        )
    )
    checks["GEPNet_G_GxE_D_H_CA_EnvHead"] = all(
        token in model_text
        for token in (
            "g_tokens",
            "gxe_tokens",
            "dominance_tokens",
            "heterozygosity_tokens",
            "_gepnet_ca",
            "environment_main_effect_head",
        )
    )
    checks["loss_1p5_PCC_0p5_MSE"] = all(
        token in epoch_text
        for token in ("MACRO_PCC_WEIGHT = 1.5", "MSE_WEIGHT = 0.5")
    )
    checks["environment_balanced_sampler"] = "Environment-balanced samples_per_env=16" in trainer_text
    checks["batch_size_128"] = BATCH_SIZE == 128

    report = {
        "status": "PASS" if checks and all(checks.values()) else "FAIL",
        "checks": checks,
        "details": details,
    }
    destination = control / "PREFLIGHT_REPORT.json"
    destination.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
