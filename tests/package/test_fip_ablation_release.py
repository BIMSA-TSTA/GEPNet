import ast
import json
import unittest
from pathlib import Path

from gepnet.paths import package_root


class FIPAblationReleaseTests(unittest.TestCase):
    def test_eight_variants_and_public_workflow(self):
        root = package_root()
        config_path = root / "analysis/ablation/ablation_config.json"
        workflow = root / "workflows/08_run_fip_ablation.py"
        model_source = root / "src/gepnet/ablation_model.py"
        for path in (config_path, workflow, model_source):
            self.assertTrue(path.is_file(), path)

        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(len(config["variants"]), 8)
        self.assertEqual(config["loss_lambda"], 0.75)
        self.assertEqual(config["pcc_loss_weight"], 1.5)
        self.assertEqual(config["mse_loss_weight"], 0.5)
        self.assertEqual(config["checkpoint_metric"], "validation_macro_pcc")
        self.assertFalse(config["test_used_for_selection"])

        ast.parse(model_source.read_text(encoding="utf-8"))
        ast.parse(workflow.read_text(encoding="utf-8"))

    def test_python_initializers_were_not_damaged_by_filename_cleanup(self):
        root = package_root()
        damaged = []
        for path in root.rglob("*.py"):
            if path.name == "test_fip_ablation_release.py":
                continue
            source = path.read_text(encoding="utf-8", errors="ignore")
            if "def init_(" in source or "super().init_(" in source:
                damaged.append(str(path.relative_to(root)))
        self.assertEqual(damaged, [])

    def test_internal_iteration_label_not_exposed_by_ablation_files(self):
        root = package_root()
        exposed = []
        for path in (root / "analysis/ablation", root / "src/gepnet/ablation_model.py", root / "workflows/08_run_fip_ablation.py"):
            candidates = path.rglob("*") if path.is_dir() else [path]
            for candidate in candidates:
                if not candidate.is_file():
                    continue
                text = candidate.read_text(encoding="utf-8", errors="ignore").lower()
                internal_label = "v" + "21"
                if internal_label in candidate.as_posix().lower() or internal_label in text:
                    exposed.append(str(candidate.relative_to(root)))
        self.assertEqual(exposed, [])


if __name__ == "__main__":
    unittest.main()
