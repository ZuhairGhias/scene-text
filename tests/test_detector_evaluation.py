"""Small deterministic tests for the official scorer and fail-closed regression guards."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_detector import verify_reference
from detector_evaluation import compare_boxes, evaluate_predictions, parse_gt, quality_guard
from detector_evaluation import require_evaluable_ground_truth

QUAD = [[0, 0], [10, 0], [10, 10], [0, 10]]
REGION = {"quad": QUAD, "score": 1.0}


class EvaluationTests(unittest.TestCase):
    def test_ignored_only_subset_cannot_claim_accuracy(self):
        with self.assertRaises(ValueError):
            require_evaluable_ground_truth([{"gt": [{"quad": QUAD, "ignored": True}]}])
        with self.assertRaises(ValueError):
            require_evaluable_ground_truth([])

    def test_valid_labeled_subset_is_evaluable(self):
        self.assertEqual(require_evaluable_ground_truth(
            [{"gt": [{"quad": QUAD, "ignored": False}]}]), 1)

    def test_gt_bom_commas_and_ignore(self):
        result = parse_gt("\ufeff0,0,10,0,10,10,0,10,hello,world\n0,0,10,0,10,10,0,10,###")
        self.assertEqual(len(result), 2)
        self.assertFalse(result[0]["ignored"])
        self.assertTrue(result[1]["ignored"])

    def test_malformed_annotation_rejected(self):
        with self.assertRaises(ValueError):
            parse_gt("0,0,10,0,broken")

    def test_perfect_prediction(self):
        records = [{"id": "img_1", "gt": [{"quad": QUAD, "ignored": False}]}]
        result = evaluate_predictions(records, {"img_1": [REGION]})
        self.assertEqual(result["fixed"]["hmean"], 1)
        self.assertEqual(len(result["per_threshold"]), 6)

    def test_extra_prediction_reduces_precision(self):
        records = [{"id": "img_1", "gt": [{"quad": QUAD, "ignored": False}]}]
        result = evaluate_predictions(records, {"img_1": [REGION, REGION]})
        self.assertEqual(result["fixed"]["precision"], 0.5)
        self.assertEqual(result["fixed"]["recall"], 1)

    def test_ignored_region_is_not_false_positive(self):
        records = [{"id": "img_1", "gt": [{"quad": QUAD, "ignored": True}]}]
        result = evaluate_predictions(records, {"img_1": [REGION]})
        self.assertEqual(result["fixed"]["hmean"], 1)

    def test_empty_predictions_rejected_by_quality_guard(self):
        records = [{"id": "img_1", "gt": [{"quad": QUAD, "ignored": False}]}]
        good = evaluate_predictions(records, {"img_1": [REGION]})["fixed"]
        bad = evaluate_predictions(records, {"img_1": []})["fixed"]
        self.assertEqual(quality_guard(good, bad)["status"], "FAIL")

    def test_missing_prediction_ids_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_predictions([{"id": "img_1", "gt": []}], {})

    def test_nonfinite_prediction_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_predictions([{"id": "img_1", "gt": []}],
                                 {"img_1": [{"quad": QUAD, "score": float("nan")}]})

    def test_quality_budgets_are_explicit(self):
        good = {"precision": 0.9, "recall": 0.8, "hmean": 0.85}
        bad = {"precision": 0.89, "recall": 0.79, "hmean": 0.84}
        self.assertEqual(quality_guard(good, bad)["status"], "FAIL")
        self.assertEqual(quality_guard(good, bad, 0.01, 0.01, 0.01)["status"], "PASS")

    def test_nan_budget_rejected(self):
        good = {"precision": 0.9, "recall": 0.8, "hmean": 0.85}
        with self.assertRaises(ValueError):
            quality_guard(good, good, float("nan"))

    def test_box_matching_is_order_independent(self):
        shifted = {"quad": (np.asarray(QUAD) + 20).tolist(), "score": 1.0}
        self.assertEqual(compare_boxes([REGION, shifted], [shifted, REGION])["status"], "PASS")
        self.assertEqual(compare_boxes([REGION], [])["status"], "FAIL")

    def test_reference_dataset_mismatch_rejected(self):
        keys = ("dataset_fingerprint", "checkpoint_sha256", "preprocessing",
                "evaluation_protocol", "operating_score_threshold")
        metadata = {name: name for name in keys}
        reference = {"metadata": copy.deepcopy(metadata)}
        verify_reference(reference, metadata)
        reference["metadata"]["dataset_fingerprint"] = "different"
        with self.assertRaises(ValueError):
            verify_reference(reference, metadata)


if __name__ == "__main__":
    unittest.main()
