import json
import unittest
from pathlib import Path

import gepnet
import gepnet.g2f
import gepnet.g2f_full
from gepnet._paths import package_root
from gepnet.g2f import SELECTED_SNPS, SEED, TASKS, TRAITS
from gepnet.loss_grid import loss_grid_parameters


class InstallablePackageTests(unittest.TestCase):
    def test_version_and_resources(self):
        self.assertEqual(gepnet.__version__, "1.2.0")
        root = package_root()
        self.assertTrue((root / "config/grid_search.json").is_file())
        self.assertTrue((root / "config/training_macro_pcc.json").is_file())
        self.assertTrue((root / "vendor/v15_architecture").is_dir())

    def test_g2f_ld16815_contract_and_runtime(self):
        self.assertEqual(SEED, 3407)
        self.assertEqual(SELECTED_SNPS, 16815)
        self.assertEqual(TASKS, 55)
        self.assertEqual(TRAITS, ("GY", "PH", "FT", "GTW", "GM"))
        module_root = Path(gepnet.g2f.__file__).resolve().parent
        self.assertTrue((module_root / "train_v21_ld16815.py").is_file())
        self.assertTrue(
            (module_root / "vendor/g2f_trainer/train_newloss_latest_external_weights.py").is_file()
        )

    def test_g2f_full427478_contract_and_runtime(self):
        from gepnet.g2f_full import EXPECTED_SNPS, MODEL_VARIANT, SEED, TASKS, TRAITS

        self.assertEqual(EXPECTED_SNPS, 427478)
        self.assertEqual(MODEL_VARIANT, "V21_RES_GQ_EKV")
        self.assertEqual(SEED, 3407)
        self.assertEqual(TASKS, 55)
        self.assertEqual(TRAITS, ("GY", "PH", "FT", "GTW", "GM"))
        module_root = Path(gepnet.g2f_full.__file__).resolve().parent
        self.assertTrue((module_root / "train_v21_full.py").is_file())
        self.assertTrue((module_root / "v21_model.py").is_file())
        self.assertTrue(
            (module_root / "vendor/g2f_trainer/train_newloss_latest_external_weights.py").is_file()
        )

    def test_methods_locked_loss_grid(self):
        root = package_root()
        base = json.loads((root / "config/training_macro_pcc.json").read_text())
        grid = json.loads((root / "config/grid_search.json").read_text())
        values = grid["parameters"]["loss_lambda"]
        self.assertEqual(values, [0.50, 0.60, 0.70, 0.75, 0.80, 0.90])
        candidates = loss_grid_parameters(base, grid)
        self.assertEqual(len(candidates), 6)
        observed = [(x["pcc_loss_weight"], x["mse_loss_weight"]) for x in candidates]
        expected = [(1.0, 1.0), (1.2, 0.8), (1.4, 0.6), (1.5, 0.5), (1.6, 0.4), (1.8, 0.2)]
        for pair, target in zip(observed, expected, strict=True):
            self.assertAlmostEqual(pair[0], target[0])
            self.assertAlmostEqual(pair[1], target[1])


if __name__ == "__main__":
    unittest.main()
