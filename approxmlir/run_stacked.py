"""Combine precision_reduce knobs across all four backbone stages.

run_precision_reduce.py changes one stage at a time. Here every stage is its
own function with its own knob, so one configuration such as "1111" (all four
stages FP16) or "0220" (stages 2 and 3 FP16 with FP32 accumulation) is a
single module that approx-opt transforms in one run.

Each configuration is four digits, one per stage 1-4:
  0  exact FP32
  1  FP16 throughout
  2  FP16 inputs, FP32 accumulation in convolutions

Needs approx-opt with approxmlir/patches/precision_reduce.patch. From the
repository root:

    export APPROX_OPT_ML=$WORK/approxMLIR/build/bin/approx-opt
    python approxmlir/run_stacked.py --device cpu
    python approxmlir/run_stacked.py --device cpu --configs 0000,1111,0110

Output change is measured against "0000" on one image. It is not F1.
"""

import argparse
import json
from pathlib import Path

import approx_runtime
import jax
import numpy as np

from dbnet_jax import dbnet, load_weights, stage
from iree_utils import compare, compile_and_load, export_mlir, time_function

ROOT = Path(__file__).resolve().parents[1]

# Exact, each stage alone was already measured; these add the combinations.
DEFAULT_CONFIGS = [
    "0000",
    "0110",  # the two best single stages
    "1110",
    "0111",
    "1111",  # everything FP16
    "2222",  # everything FP16 with FP32 accumulation
    "1221",
    "2112",
]


def model_with_named_stages(weights):
    """DBNet where every backbone stage is a separate function stage1..stage4."""
    named = {}
    for number in (1, 2, 3, 4):

        def exact_stage(x, number=number):
            return stage(x, weights, number)

        exact_stage.__name__ = f"stage{number}"
        named[number] = jax.jit(exact_stage)

    def run_stage(x, weights, n):
        return named[n](x)

    return lambda image: dbnet(image, weights, run_stage)


def annotations(config):
    lines = []
    for number, digit in zip((1, 2, 3, 4), config):
        name = f"stage{number}"
        lines.append(
            f'  "approx.util.annotation.convert_to_call"() <{{func_name = "{name}"}}> : () -> ()\n'
            f'  "approx.util.annotation.knob"() <{{func_name = "{name}"}}> : () -> ()\n'
            f'  "approx.util.annotation.transform"() <{{func_name = "{name}", '
            f'transform_type = "precision_reduce", knob_val = {digit} : i32}}> : () -> ()'
        )
    return "\n".join(lines) + "\n"


def check_config(config):
    if len(config) != 4 or any(c not in "012" for c in config):
        raise SystemExit(f"bad config {config!r}: use four digits 0, 1 or 2")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default=",".join(DEFAULT_CONFIGS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cuda-target", default="sm_80")
    parser.add_argument("--weights", default=ROOT / "models/dbnet_resnet18_weights.npz")
    parser.add_argument("--input", default=ROOT / "models/input_img5.npy")
    parser.add_argument("--save-mlir", action="store_true")
    parser.add_argument("--out", default=ROOT / "results/stacked")
    args = parser.parse_args()

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for config in configs:
        check_config(config)
    if configs[0] != "0000":
        configs.insert(0, "0000")  # the reference

    weights = load_weights(args.weights)
    x = np.load(args.input)
    exported = export_mlir(model_with_named_stages(weights), x)
    for number in (1, 2, 3, 4):
        if f"@stage{number}(" not in exported:
            raise RuntimeError(f"JAX did not keep stage{number} as a separate function")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Input {x.shape}, device {args.device}")
    print(f"{'config':>6} {'latency ms':>11} {'speedup':>8} {'max diff':>9} {'pixels changed':>15}")

    rows = []
    reference = reference_ms = None
    for config in configs:
        annotated = approx_runtime.inject_annotations_text(exported, annotations(config))
        transformed = approx_runtime.compile(annotated)
        for number, digit in zip((1, 2, 3, 4), config):
            if digit != "0" and f"call @approx_stage{number}_fp16_k{digit}(" not in transformed:
                raise RuntimeError(f"{config}: stage{number} was not redirected")
        if args.save_mlir:
            (out / f"{config}.mlir").write_text(transformed)

        run = compile_and_load(transformed, args.device, args.cuda_target)
        output, latency = time_function(run, x)
        if reference is None:
            reference, reference_ms = output, latency
        difference, changed = compare(output, reference)
        rows.append(
            {
                "config": config,
                "latency_ms": latency,
                "speedup": reference_ms / latency,
                "max_diff": float(difference),
                "pixels_changed_pct": float(changed),
            }
        )
        print(
            f"{config:>6} {latency:11.2f} {reference_ms / latency:7.2f}x "
            f"{difference:9.2e} {changed:14.3f}%",
            flush=True,
        )

    (out / f"results_{args.device}.json").write_text(json.dumps(rows, indent=2))
    print(f"Saved {out / f'results_{args.device}.json'}")


if __name__ == "__main__":
    main()
