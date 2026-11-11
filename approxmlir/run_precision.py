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
import subprocess
import sys
import tempfile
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
    parser.add_argument("--configs", help="comma-separated choices, e.g. 0000,0010")
    # Internal: run one configuration and save its output (used by the parent).
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        run_one(args)
        return

    x = np.load(args.input)

    configs = DEFAULT_CONFIGS
    if args.all:
        configs = ["".join(bits) for bits in product("01", repeat=4)]
    if args.configs:
        configs = args.configs.split(",")
    if configs[0] != "0000":
        configs = ["0000"] + [c for c in configs if c != "0000"]

    print(f"Input {x.shape}, device {args.device}")
    print(
        f"{'stages in FP16':>14} {'latency ms':>11} {'speedup':>8} "
        f"{'max diff':>9} {'pixels changed':>15}"
    )

    # Each configuration runs in its own process: an IREE CUDA runtime error
    # in one (seen as "hal.device.queue.dealloca: INVALID_ARGUMENT") would
    # otherwise stop the whole sweep.
    reference = None
    reference_ms = None
    tmp = Path(tempfile.mkdtemp(prefix="run_precision_"))
    for config in configs:
        out = tmp / f"{config}.npy"
        command = [sys.executable, __file__, "--child", config, "--out", str(out),
                   "--device", args.device, "--cuda-target", args.cuda_target,
                   "--weights", str(args.weights), "--input", str(args.input)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0 or not out.exists():
            lines = [l for l in result.stderr.strip().splitlines() if l.strip()]
            reason = next((l for l in reversed(lines) if "Error" in l), lines[-1] if lines else "unknown error")
            print(f"{config:>14}  FAILED: {reason[:160]}", flush=True)
            continue

        latency = float(result.stdout.strip().splitlines()[-1])
        output = np.load(out)
        if reference is None:
            if config != "0000":
                raise SystemExit("FP32 reference (0000) failed; nothing to compare against")
            reference, reference_ms = output, latency

        difference, changed = compare(output, reference)
        print(
            f"{config:>14} {latency:11.2f} {reference_ms / latency:7.2f}x "
            f"{difference:9.2e} {changed:14.3f}%",
            flush=True,
        )


def run_one(args):
    """Child process: compile and time one configuration, save its output."""
    weights = load_weights(args.weights)
    x = np.load(args.input)
    mlir = export_mlir(model_for(args.child, weights), x)
    run = compile_and_load(mlir, args.device, args.cuda_target)
    output, latency = time_function(run, x)
    np.save(args.out, output)
    print(latency)

if __name__ == "__main__":
    main()
