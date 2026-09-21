#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from g2f_common import SEED, TRAITS

model = (ROOT / "src/model.py").read_text(encoding="utf-8")
epoch = (ROOT / "src/training_epoch.py").read_text(encoding="utf-8")
entry = (ROOT / "src/train_full.py").read_text(encoding="utf-8")
trainer = (ROOT / "vendor/g2f_trainer/train_with_external_weights.py").read_text(encoding="utf-8")

assert SEED == 3407
assert TRAITS == ["GY", "PH", "FT", "GTW", "GM"]
assert "standalone_environment_head" in model
assert "global_mse_weight*mse + pcc_loss_weight*macro_pcc" in epoch
assert "loss_search_contract" in entry
for option in ("--pcc-loss-weight", "--global-mse-weight", "--selection-only"):
    assert option in trainer, option

print("G2F_FULL427478_STATIC_VALIDATION_PASS")
