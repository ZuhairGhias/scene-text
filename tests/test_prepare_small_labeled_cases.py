"""Checks for fixed-shape, aspect-preserving labeled fixture preparation."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_small_labeled_cases import prepare_fixed, select_records


class PreparationTests(unittest.TestCase):
    def test_record_selection_uses_explicit_offset(self):
        self.assertEqual(select_records(list(range(5)), 2, 2), [2, 3])

    def test_wide_image_is_scaled_and_padded_without_stretching(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        tensor, metadata = prepare_fixed(image)
        self.assertEqual(tuple(tensor.shape), (1, 3, 192, 320))
        self.assertEqual(metadata["resized_hw"], [160, 320])
        self.assertEqual(metadata["scale_xy"], [1.6, 1.6])

    def test_tall_image_keeps_its_origin(self):
        image = np.zeros((200, 100, 3), dtype=np.uint8)
        tensor, metadata = prepare_fixed(image)
        self.assertEqual(tuple(tensor.shape), (1, 3, 192, 320))
        self.assertEqual(metadata["resized_hw"], [192, 96])
        self.assertEqual(metadata["scale_xy"], [0.96, 0.96])


if __name__ == "__main__":
    unittest.main()
