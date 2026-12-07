"""Preparation must remain read-only and keep every fitting cell disabled by default."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from risk_ai.config import PROJECT_DIR
from risk_ai.step5_preparation import DEFAULT_PREPARATION, sha256, verify_preparation


@unittest.skipUnless((DEFAULT_PREPARATION / "manifest.json").is_file(), "Prepared snapshot required")
class PreparationSafetyTests(unittest.TestCase):
    def test_preflight_verifies_snapshot_without_fitting_or_writing(self):
        paths = list(DEFAULT_PREPARATION.glob("*.*"))
        before = {p.name: sha256(p) for p in paths}
        with patch("risk_ai.modeling.run_walk_forward", side_effect=AssertionError("fit forbidden")) as validation, \
                patch("risk_ai.modeling.fit_final_models", side_effect=AssertionError("fit forbidden")) as final:
            manifest = verify_preparation()
            self.assertFalse(manifest["training_performed"])
            validation.assert_not_called()
            final.assert_not_called()
        self.assertEqual(before, {p.name: sha256(p) for p in paths})

    def test_preflight_rejects_changed_file_code_and_environment(self):
        manifest = json.loads((DEFAULT_PREPARATION / "manifest.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            changed = dict(manifest)
            changed["files_sha256"] = {"requirements-training.lock.txt": manifest["files_sha256"]["requirements-training.lock.txt"]}
            (folder / "requirements-training.lock.txt").write_text("changed", encoding="utf-8")
            (folder / "manifest.json").write_text(json.dumps(changed), encoding="utf-8")
            with self.subTest(check="file"), self.assertRaisesRegex(ValueError, "modifié"):
                verify_preparation(folder)
            changed["files_sha256"] = {}
            changed["code_sha256"] = {"risk_ai/features.py": "0" * 64}
            (folder / "manifest.json").write_text(json.dumps(changed), encoding="utf-8")
            with self.subTest(check="code"), self.assertRaisesRegex(ValueError, "Code modifié"):
                verify_preparation(folder)
        with patch("risk_ai.step5_preparation.environment", return_value={"python": "different"}):
            with self.subTest(check="environment"), self.assertRaisesRegex(ValueError, "Environnement différent"):
                verify_preparation()

    def test_prepared_notebook_compiles_and_blocks_each_fitting_cell(self):
        notebook = json.loads((PROJECT_DIR / "train_risk_step5_prepared.ipynb").read_text(encoding="utf-8"))
        guarded = 0
        with patch("risk_ai.modeling.run_walk_forward", side_effect=AssertionError("fit forbidden")) as validation, \
                patch("risk_ai.modeling.fit_final_models", side_effect=AssertionError("fit forbidden")) as final:
            for i, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"])
                compile(source, f"cell_{i}", "exec")
                if "RUN_TRAINING =" in source:
                    self.assertIn("RUN_TRAINING = False", source)
                if "run_walk_forward(" in source or "fit_final_models(" in source:
                    guarded += 1
                    with self.assertRaisesRegex(RuntimeError, "Training disabled"):
                        exec(compile(source, f"cell_{i}", "exec"), {"RUN_TRAINING": False})
            validation.assert_not_called()
            final.assert_not_called()
        self.assertEqual(guarded, 2)
