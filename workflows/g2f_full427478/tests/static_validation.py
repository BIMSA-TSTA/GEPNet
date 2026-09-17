#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from g2f_common import SEED, TRAITS

model = (ROOT / "src/v21_model.py").read_text(encoding="utf-8")
epoch = (ROOT / "src/v21_epoch.py").read_text(encoding="utf-8")
entry = (ROOT / "src/train_v21_full.py").read_text(encoding="utf-8")
assert SEED == 3407
assert TRAITS == ["GY", "PH", "FT", "GTW", "GM"]
assert "MODEL_NAME=\"V21-Dosage-V15ResidualCA-EnvHead-FixedDH\"" in model
assert "standalone_environment_head\":True" in model
assert "MACRO_PCC_WEIGHT = 1.5" in epoch
assert "MSE_WEIGHT = 0.5" in epoch
assert "V21_RES_GQ_EKV" in entry
assert not (ROOT / "src/v18_model.py").exists()
assert not (ROOT / "src/v25_model.py").exists()
print("G2F_FULL427478_V21_STATIC_VALIDATION_PASS")
