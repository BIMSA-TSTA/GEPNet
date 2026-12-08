#!/usr/bin/env python3
"""Run the established full GEPNet model on the locked G2F LD16815 panel."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE
TRAINER = HERE / "vendor/g2f_trainer/train_with_external_weights.py"
ARCHITECTURE = HERE / "vendor/g2f_trainer/architecture"
sys.path.insert(0, str(HERE))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train full GEPNet on the locked G2F LD16,815 panel."
    )
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--snp-root", type=Path, required=True)
    known, remaining = parser.parse_known_args()

    required_snp_files = (
        "hybrid_snp_train_index.csv",
        "hybrid_snp_test_index.csv",
        "hybrid_snp_train.memmap",
        "hybrid_snp_test.memmap",
        "snp_all_meta.json",
        "full_snp_train_mean.npy",
        "full_snp_train_std.npy",
        "full_snp_train_median.npy",
        "snp_info.csv",
    )
    if not TRAINER.is_file():
        raise FileNotFoundError(TRAINER)
    if not known.train_csv.is_file():
        raise FileNotFoundError(known.train_csv)
    missing = [name for name in required_snp_files if not (known.snp_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"LD16815 SNP runtime is incomplete: {missing}")

    from .model import architecture_audit, patch_g2f_base

    spec = importlib.util.spec_from_file_location("gepnet_ld16815_runtime", TRAINER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    module.TRAIN_MASTER = known.train_csv.resolve()
    module.SNP_DIR = known.snp_root.resolve()
    module.load_patched_v15_base = lambda args: patch_g2f_base(
        architecture_dir=ARCHITECTURE,
        args=args,
    )

    sys.argv = [str(TRAINER), *remaining]
    module.main()

    output_dir = None
    for index, value in enumerate(remaining):
        if value == "--output-dir" and index + 1 < len(remaining):
            output_dir = Path(remaining[index + 1])
            break

    if output_dir is None:
        return
    audit = architecture_audit()
    for filename in ("metrics.json", "model_architecture.json"):
        path = output_dir / filename
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.update(
            {
                "model": "GEPNet-FULL-G2F-LD16815",
                "model_mode": "FULL",
                "architecture_audit": audit,
                "same_panel_as_ge_biformer": True,
                "selected_snps": 16815,
                "seed": 3407,
                "loss_search_contract": {
                    "loss_lambda": [0.50, 0.60, 0.70, 0.75, 0.80, 0.90],
                    "pcc_weight": "2 * loss_lambda",
                    "mse_weight": "2 * (1 - loss_lambda)",
                    "selection_metric": "validation_macro_pcc",
                    "paired_candidates": 6,
                },
            }
        )
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
