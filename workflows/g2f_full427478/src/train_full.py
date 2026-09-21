#!/usr/bin/env python3
"""Train the formal full-SNP G2F GEPNet model (full_snp_gepnet)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
TRAINER = HERE / "vendor/g2f_trainer/train_with_external_weights.py"
ARCHITECTURE = HERE / "vendor/g2f_trainer/architecture"
sys.path.insert(0, str(HERE))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train full_snp_gepnet on the full 427,478-SNP G2F input."
    )
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument(
        "--snp-root",
        type=Path,
        required=True,
        help="Directory containing the full 427,478-SNP memmaps and metadata.",
    )
    known, remaining = parser.parse_known_args()

    if not TRAINER.is_file():
        raise FileNotFoundError(TRAINER)
    if not known.train_csv.is_file():
        raise FileNotFoundError(known.train_csv)
    if not known.snp_root.is_dir():
        raise FileNotFoundError(known.snp_root)

    from .model import MODEL_NAME, architecture_audit, patch_g2f_base

    spec = importlib.util.spec_from_file_location("g2f_gepnet_full_runtime", TRAINER)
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

    for filename in ("metrics.json", "model_architecture.json"):
        path = output_dir / filename
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        payload.update(
            {
                "training_variant": "full_snp_gepnet",
                "model_name": MODEL_NAME,
                "architecture_audit": architecture_audit(),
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
