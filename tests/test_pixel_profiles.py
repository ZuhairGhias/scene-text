"""Offline checks for the Pixel precision study. Standard library only."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

GPU = Path(__file__).resolve().parents[1] / "experiments/pixel_gpu"
sys.path.insert(0, str(GPU))

from build_profiles import fp32_interface, split_stage4
from paired.blocks import block_means, replay, summarize
from phase_conv import rewrite


class TimingTests(unittest.TestCase):
    def test_control_is_denominator_in_both_load_orders(self):
        for block, reverse in [(1, False), (2, True)]:
            self.assertEqual(block_means([9, 12, 16, 11], block, reverse), (10, 14))
            self.assertEqual(block_means([12, 9, 11, 16], block, not reverse), (10, 14))

    def test_median_of_ratios_is_not_ratio_of_medians(self):
        _, _, change, wins = summarize([(10, 12), (100, 80), (200, 220)])
        self.assertAlmostEqual(change, 10)
        self.assertEqual(wins, 1)

    def test_recorded_comparisons(self):
        data = GPU / "results/profiles"
        pairs = replay(data / "blocks.csv")
        builds = json.loads((data / "builds.json").read_text())["models"]
        self.assertEqual(len(pairs), 15)
        self.assertEqual(sum(map(len, pairs.values())), 312)
        for (control, candidate), blocks in pairs.items():
            self.assertTrue(builds[control]["repeat_identical"])
            self.assertTrue(builds[candidate]["repeat_identical"])
            self.assertEqual(len(blocks), 12 if candidate.endswith(("-1111", "-2222")) else 24)
        for width, expected, wins in [(32, 5.52, 7), (64, 3.33, 10), (128, 3.32, 10)]:
            _, _, change, count = summarize(pairs[f"{width}-0000", f"{width}-whole"])
            self.assertEqual((round(change, 2), count), (expected, wins))


class GraphTests(unittest.TestCase):
    def test_stage4_barrier_sits_after_widening(self):
        graph = ("    %9 = stablehlo.convert %8 : (tensor<1x512x6x10xf16>) -> tensor<1x512x6x10xf32>\n"
                 "    return %9 : tensor<1x512x6x10xf32>")
        split = split_stage4(graph)
        self.assertIn("util.optimization_barrier %9 : tensor<1x512x6x10xf32>", split)
        self.assertIn("return %after_cast : tensor<1x512x6x10xf32>", split)
        with self.assertRaisesRegex(ValueError, "Stage 4"):
            split_stage4(graph.replace("512x6x10", "256x12x20"))

    def test_whole_model_keeps_fp32_call_boundary(self):
        graph = ("  util.func public @dbnet(%arg0: tensor<1x3x192x320xf16>) -> tensor<1x192x320xf16> {\n"
                 "    util.return %42 : tensor<1x192x320xf16>\n  }")
        wrapped = fp32_interface(graph)
        self.assertIn("@dbnet(%image: tensor<1x3x192x320xf32>)", wrapped)
        self.assertIn("arith.truncf %value : f32 to f16", wrapped)
        self.assertIn("ins(%42 : tensor<1x192x320xf16>)", wrapped)
        self.assertIn("arith.extf %value : f16 to f32", wrapped)
        self.assertIn("util.return %map32 : tensor<1x192x320xf32>", wrapped)

    def test_upsampling_permits_only_default_strides(self):
        conv = ("    %1 = stablehlo.convolution(%x, %w) dim_numbers = "
                "[b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = "
                "{pad = [[1, 1], [1, 1]], lhs_dilate = [2, 2]} "
                "{batch_group_count = 1 : i64, feature_group_count = 1 : i64} : "
                "(tensor<1x64x48x80xf32>, tensor<64x64x2x2xf32>) -> tensor<1x64x96x160xf32>\n")
        with TemporaryDirectory() as tmp:
            src, dest = Path(tmp) / "source", Path(tmp) / "direct"
            src.write_text(conv + conv.replace("%1", "%2"))
            rewrite(src, dest)
            self.assertEqual(dest.read_text().count("stablehlo.dot_general"), 2)
            src.write_text(conv + conv.replace("pad =", "stride = [2, 2], pad ="))
            with self.assertRaisesRegex(ValueError, "matched 1"):
                rewrite(src, dest)
