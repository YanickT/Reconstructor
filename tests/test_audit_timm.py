"""Tests of audit logic only: no timm import or model construction."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_timm", ROOT / "tools/audit_timm.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AuditTests(unittest.TestCase):
    def test_current_dispatch(self):
        handlers, missing = audit.dispatch_policy((ROOT / "reconstructions/reconstruction.py").read_text())
        self.assertIn("nn.Conv2d", handlers)
        self.assertIn("nn.Linear", handlers)
        self.assertEqual(missing, {"components.Attention", "components.PosEncoding"})
        self.assertNotIn("nn.Conv2d", missing)  # conditional padding failure is not total lack of support
        self.assertNotIn("nn.BatchNorm2d", handlers)

    def test_changed_dispatch_fails_explicitly(self):
        with self.assertRaises(ValueError):
            audit.dispatch_policy('def get_reco_module(module):\n match module:\n  case _: pass\n')

    def test_aggregate_counts_distinct_models_and_hidden_occurrences(self):
        def layer(path, reached):
            return {"path": path, "type": "example.Block", "status": "opaque_block", "reached_by_layout": reached}
        rows = [{"model": "a", "layers": [layer("one", True), layer("two", False)]},
                {"model": "b", "layers": [layer("one", True)]},
                {"model": "failed", "status": "error", "layers": []}]
        gap, = audit.aggregate(rows)
        self.assertEqual(gap["models"], ["a", "b"])
        self.assertEqual(gap["model_count"], 2)
        self.assertEqual(gap["instances"], 3)
        self.assertEqual(gap["reached_instances"], 2)

    def test_reports_preserve_failed_models(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            output = Path(directory)
            results = [{"model": "broken", "status": "error", "layers": [], "error": "construction failed"}]
            audit.write_reports(output, results, {"timm_version": "test", "selected_models": 2})
            self.assertIn("construction failed", (output / "SUMMARY.md").read_text())
            self.assertIn("broken", (output / "models.csv").read_text())
            self.assertTrue((output / "missing_layers.csv").exists())
            self.assertFalse((output / "report.json.tmp").exists())

    def test_output_cannot_escape_project(self):
        with self.assertRaises(ValueError):
            audit.project_path(ROOT.parent)
        self.assertEqual(audit.project_path(ROOT / "audit_results"), ROOT / "audit_results")


if __name__ == "__main__":
    unittest.main()
