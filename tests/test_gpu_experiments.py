"""Small checks for the profiling, timing and scoring paths. No GPU or downloads needed."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/pixel_gpu"))

from dataset import score
from dbnet import DBNet
from legalize_grid import factor_grid
from profile_detector import block_regions
from repeat import retained_ms


class ExperimentTests(unittest.TestCase):
    def test_profile_covers_stem_backbone_neck_and_head(self):
        model = DBNet().eval()
        with torch.inference_mode(), block_regions(model) as shapes:
            model(torch.zeros(1, 3, 32, 32))
        self.assertEqual(len(shapes), 10)
        self.assertIn("block::stem.conv", shapes)
        self.assertIn("block::backbone.layer4", shapes)
        self.assertIn("block::neck", shapes)
        self.assertIn("block::head", shapes)

    def test_timing_excludes_warmups_and_aggregates(self):
        rows = [
            {"run_type": "iteration", "iterations": 5, "time_unit": "us", "real_time": t}
            for t in (9000, 8000, 1100, 1200, 1300)
        ]
        rows.append({"run_type": "aggregate", "real_time": 999})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "timing.json"
            path.write_text(json.dumps({"benchmarks": rows}))
            self.assertEqual(retained_ms(path), [1.1, 1.2, 1.3])

    def test_split_grid_preserves_workgroup_count(self):
        x, y = factor_grid(122880)
        self.assertEqual(x * y, 122880)
        self.assertLessEqual(max(x, y), 65535)

    def test_rejects_same_map_directory(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            score(SimpleNamespace(baseline=ROOT, candidate=ROOT))


if __name__ == "__main__":
    unittest.main()
