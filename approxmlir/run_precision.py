"""Measure the speed and output change from running backbone stages in FP16.

Uses plain IREE (no ApproxMLIR). Each configuration is four digits, one per
backbone stage: 0 keeps that stage in FP32, 1 runs it in FP16. "0000" is the
FP32 reference and "1111" runs the whole backbone in FP16.

Run from the repository root after check_jax_port.py:

    python approxmlir/run_precision.py --device cuda
    python approxmlir/run_precision.py --device cuda --all    # all 16 choices

Output change is measured against the FP32 reference on one image. It is not
detection accuracy (F1); that needs the full ICDAR2015 evaluation.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from dbnet_jax import dbnet, load_weights, stage
from iree_utils import compare, compile_and_load, export_mlir, fp16_stage, time_function

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = ["0000", "1000", "0100", "0010", "0001", "1111"]


def model_for(config, weights):
    """Return DBNet with the stages marked 1 in `config` running in FP16."""

    def run_stage(x, weights, number):
        if config[number - 1] == "1":
            return fp16_stage(x, weights, number)
        return stage(x, weights, number)

    return lambda image: dbnet(image, weights, run_stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--cuda-target", default="sm_80")
    parser.add_argument("--weights", default=ROOT / "models/dbnet_resnet18_weights.npz")
    parser.add_argument("--input", default=ROOT / "models/input_img5.npy")
    parser.add_argument("--all", action="store_true", help="run all 16 choices")
    args = parser.parse_args()

    weights = load_weights(args.weights)
    x = np.load(args.input)

    configs = DEFAULT_CONFIGS
    if args.all:
        configs = ["".join(bits) for bits in product("01", repeat=4)]

    print(f"Input {x.shape}, device {args.device}")
    print(
        f"{'stages in FP16':>14} {'latency ms':>11} {'speedup':>8} "
        f"{'max diff':>9} {'pixels changed':>15}"
    )

    reference = None
    reference_ms = None
    for config in configs:
        mlir = export_mlir(model_for(config, weights), x)
        run = compile_and_load(mlir, args.device, args.cuda_target)
        output, latency = time_function(run, x)

        if reference is None:  # the first configuration must be "0000"
            reference, reference_ms = output, latency

        difference, changed = compare(output, reference)
        print(
            f"{config:>14} {latency:11.2f} {reference_ms / latency:7.2f}x "
            f"{difference:9.2e} {changed:14.3f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
