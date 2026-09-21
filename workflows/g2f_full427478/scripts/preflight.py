#!/usr/bin/env python3
"""Validate the full-SNP G2F GEPNet inputs without training."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from g2f_common import extension_gwas_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--five-trait-root", type=Path, required=True)
    parser.add_argument("--g2f-full-root", type=Path, required=True)
    parser.add_argument("--snp-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/prepare.py"),
            "--five-trait-root",
            str(args.five_trait_root),
            "--g2f-full-root",
            str(args.g2f_full_root),
            "--output-root",
            str(args.output_root),
        ],
        check=True,
    )

    output_root = args.output_root.expanduser().resolve()
    five_trait_root = args.five_trait_root.expanduser().resolve()
    g2f_full_root = args.g2f_full_root.expanduser().resolve()
    task_map = pd.read_csv(output_root / "control/g2f_full427478_task_map.csv")
    missing: list[str] = []

    try:
        snp_root = args.snp_root.expanduser().resolve()
        metadata = json.loads((snp_root / "snp_all_meta.json").read_text(encoding="utf-8"))
        n_snps = int(metadata["n_snps"])
        if n_snps != 427478:
            missing.append(f"full-SNP metadata reports n_snps={n_snps}, expected 427478")
    except Exception as error:
        snp_root = None
        n_snps = None
        missing.append(f"full-SNP runtime: {type(error).__name__}: {error}")

    yield_manifest = pd.read_csv(
        g2f_full_root / "yield_control/exgep_environment_holdout_joint_holdout_final2022_task_manifest.csv",
        low_memory=False,
    )
    extension_manifest = pd.read_csv(
        five_trait_root / "data/manifests/task_manifest.csv", low_memory=False
    )
    prior_count = 0
    for task in task_map.itertuples(index=False):
        try:
            if str(task.scope) == "yield":
                row = yield_manifest.loc[
                    pd.to_numeric(yield_manifest.task_id).eq(int(task.source_task_id))
                ].iloc[0]
                weight_row = yield_manifest.loc[
                    pd.to_numeric(yield_manifest.task_id).eq(int(row.weight_task_id))
                ].iloc[0]
                directory = (
                    g2f_full_root
                    / "yield_control/fast_emmax_weights"
                    / str(weight_row.output_key)
                )
            else:
                row = extension_manifest.loc[
                    extension_manifest.task_id.astype(str).eq(str(task.source_task_id))
                ].iloc[0]
                gwas_row = extension_gwas_row(five_trait_root, row)
                directory = (
                    g2f_full_root / "extension/fast_emmax/cache" / str(gwas_row.cache_key)
                )
            required = ("g_weight.npy", "gxe_weight.npy", "gwas_snp_index.csv")
            absent = [name for name in required if not (directory / name).is_file()]
            if absent:
                missing.append(f"{directory}: {absent}")
            else:
                prior_count += 1
        except Exception as error:
            missing.append(
                f"{task.trait}/{task.scenario}/{task.source_task_id}: "
                f"{type(error).__name__}: {error}"
            )

    required_sources = (
        ROOT / "src/train_full.py",
        ROOT / "src/model.py",
        ROOT / "src/training_epoch.py",
        ROOT / "vendor/g2f_trainer/train_with_external_weights.py",
    )
    missing.extend(str(path) for path in required_sources if not path.is_file())
    report = {
        "status": "PASS" if not missing and prior_count == 55 else "FAIL",
        "dataset": "G2F",
        "variant": "full_snp_gepnet",
        "n_snps": n_snps,
        "snp_root": str(snp_root) if snp_root else None,
        "tasks": len(task_map),
        "train_only_prior_sets": prior_count,
        "loss": "paired PCC/MSE validation search",
        "checkpoint_selection": "validation MacroPCC",
        "missing_count": len(missing),
        "missing": missing[:100],
    }
    (output_root / "control/PREFLIGHT_REPORT.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
