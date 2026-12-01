"""Behavior checks for paired DBNet probability-map evaluation."""
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_candidate_maps import compare_maps, evaluate_labeled, load_map


META = {"original_hw": [64, 64], "resized_hw": [64, 64],
        "scale_xy": [1.0, 1.0]}


class CandidateMapTests(unittest.TestCase):
    def test_raw_output_map_has_exact_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.f32"
            np.zeros((64, 64), dtype="<f4").tofile(path)
            self.assertEqual(load_map(path, 64, 64).shape, (64, 64))
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaises(ValueError):
                load_map(path, 64, 64)

    def test_identical_maps_preserve_region(self):
        reference = np.zeros((64, 64), dtype=np.float32)
        reference[12:30, 12:30] = 0.9
        result = compare_maps(reference, reference.copy(), META)
        self.assertEqual(result["threshold_pixel_changes"], 0)
        self.assertEqual(result["reference_regions"], 1)
        self.assertEqual(result["candidate_regions"], 1)
        self.assertEqual(result["minimum_matched_box_iou"], 1.0)
        self.assertEqual(result["matched_boxes"][0]["iou"], 1.0)

    def test_small_map_change_can_preserve_region(self):
        reference = np.zeros((64, 64), dtype=np.float32)
        reference[12:30, 12:30] = 0.9
        candidate = reference.copy()
        candidate[15, 15] = 0.29
        result = compare_maps(reference, candidate, META)
        self.assertEqual(result["threshold_pixel_changes"], 1)
        self.assertEqual(result["reference_regions"], 1)
        self.assertEqual(result["candidate_regions"], 1)

    def test_shape_and_nonfinite_maps_are_rejected(self):
        reference = np.zeros((64, 64), dtype=np.float32)
        with self.assertRaises(ValueError):
            compare_maps(reference, np.zeros((32, 32), dtype=np.float32), META)
        reference[0, 0] = np.nan
        with self.assertRaises(ValueError):
            compare_maps(reference, np.zeros((64, 64), dtype=np.float32), META)

    def test_inconsistent_image_scale_is_rejected(self):
        blank = np.zeros((64, 64), dtype=np.float32)
        wrong = {**META, "scale_xy": [0.5, 0.5]}
        with self.assertRaises(ValueError):
            compare_maps(blank, blank, wrong)

    def test_labeled_comparison_detects_missed_region(self):
        reference = np.zeros((64, 64), dtype=np.float32)
        reference[12:30, 12:30] = 0.9
        candidate = np.zeros_like(reference)
        gt = [{"quad": [[8, 8], [34, 8], [34, 34], [8, 34]], "ignored": False}]
        result = evaluate_labeled([{"id": "scene-1", "reference": reference,
                                    "candidate": candidate, "metadata": META, "gt": gt}],
                                  score_threshold=0.5)
        self.assertGreater(result["f1_drop"], 0)
        self.assertEqual(result["reference"]["recall"], 1.0)
        self.assertEqual(result["candidate"]["recall"], 0.0)

    def test_labeled_comparison_requires_ground_truth(self):
        blank = np.zeros((64, 64), dtype=np.float32)
        with self.assertRaises(ValueError):
            evaluate_labeled([{"id": "scene-1", "reference": blank,
                               "candidate": blank, "metadata": META}], 0.5)


if __name__ == "__main__":
    unittest.main()
