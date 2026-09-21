#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protocol import BATCH_SIZE, EPOCHS, PATIENCE, SELECTED_SNPS, SEED

mapping = {
    "training_epoch.py": ROOT / "src/training_epoch.py",
    "g2f_common.py": ROOT / "src/g2f_common.py",
    "train_with_external_weights.py": ROOT / "vendor/g2f_trainer/train_with_external_weights.py",
    "base_genotype_model.py": ROOT / "vendor/g2f_trainer/architecture/base_genotype_model.py",
    "cross_attention_model.py": ROOT / "vendor/g2f_trainer/architecture/cross_attention_model.py",
    "fusion_model.py": ROOT / "vendor/g2f_trainer/architecture/fusion_model.py",
    "ordered_gate_model.py": ROOT / "vendor/g2f_trainer/architecture/ordered_gate_model.py",
    "ge_biformer_run_manifest_55.csv": ROOT / "state/ge_biformer_run_manifest_55.csv",
}
for name, path in mapping.items():
    assert path.is_file(), name

model = (ROOT / "src/model.py").read_text()
for token in (
    'MODEL_MODE = "FULL"', "def remove_g(self): return False",
    "def remove_gxe(self): return False", "def remove_d(self): return False",
    "def remove_h(self): return False", "def remove_ca(self): return False",
    "def remove_env_head(self): return False", "prediction = genetic_prediction + environment_prediction",
    "instantiate_gepnet_full", "base.run_epoch_v13 = run_epoch_gepnet",
):
    assert token in model, token

epoch = (ROOT / "src/training_epoch.py").read_text()
assert "global_mse_weight*mse + pcc_loss_weight*macro_pcc" in epoch
trainer = (ROOT / "vendor/g2f_trainer/train_with_external_weights.py").read_text()
for option in ("--pcc-loss-weight", "--global-mse-weight", "--selection-only"):
    assert option in trainer, option
assert (SEED, SELECTED_SNPS, EPOCHS, PATIENCE, BATCH_SIZE) == (3407, 16815, 60, 5, 128)
print("STATIC_FULL_GEPNet_PROTOCOL_PASS")
