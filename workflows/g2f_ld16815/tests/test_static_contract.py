#!/usr/bin/env python3
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protocol import BATCH_SIZE, EPOCHS, PATIENCE, SELECTED_SNPS, SEED

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

provenance = json.loads((ROOT / "SOURCE_PROVENANCE.json").read_text())
mapping = {
    "v21_epoch.py": ROOT / "src/v21_epoch.py",
    "g2f_common.py": ROOT / "src/g2f_common.py",
    "train_newloss_latest_external_weights.py": ROOT / "vendor/g2f_trainer/train_newloss_latest_external_weights.py",
    "train_predict_v13_b123_pseudom3_refit.py": ROOT / "vendor/g2f_trainer/v15_architecture/train_predict_v13_b123_pseudom3_refit.py",
    "train_predict_v15_cross_attention_pseudom3_refit.py": ROOT / "vendor/g2f_trainer/v15_architecture/train_predict_v15_cross_attention_pseudom3_refit.py",
    "train_predict_v15_fusion_ablation.py": ROOT / "vendor/g2f_trainer/v15_architecture/train_predict_v15_fusion_ablation.py",
    "train_predict_v15_teacher_ordergate.py": ROOT / "vendor/g2f_trainer/v15_architecture/train_predict_v15_teacher_ordergate.py",
    "ge_biformer_run_manifest_55.csv": ROOT / "state/ge_biformer_run_manifest_55.csv",
}
for name, path in mapping.items():
    assert digest(path) == provenance["source_hashes"][name], name

model = (ROOT / "src/v21_full_model.py").read_text()
for token in (
    'MODEL_MODE = "FULL"', "def remove_g(self): return False",
    "def remove_gxe(self): return False", "def remove_d(self): return False",
    "def remove_h(self): return False", "def remove_ca(self): return False",
    "def remove_env_head(self): return False", "prediction = genetic_prediction + environment_prediction",
    "instantiate_v21_full", "base.run_epoch_v13 = run_epoch_v21",
):
    assert token in model, token

epoch = (ROOT / "src/v21_epoch.py").read_text()
assert "MACRO_PCC_WEIGHT = 1.5" in epoch
assert "MSE_WEIGHT = 0.5" in epoch
assert "loss = MSE_WEIGHT*mse + MACRO_PCC_WEIGHT*macro_pcc" in epoch
assert (SEED, SELECTED_SNPS, EPOCHS, PATIENCE, BATCH_SIZE) == (3407, 16815, 60, 5, 128)
print("STATIC_FULL_V21_PROTOCOL_PASS")
