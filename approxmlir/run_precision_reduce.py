"""Let ApproxMLIR generate the FP16 backbone stage itself (S4).

run_knob.py swaps a stage for an FP16 function that we write in JAX and paste
into the module. This script uses the new "precision_reduce" transform
instead: approx-opt clones the exact stage and rewrites the copy to FP16, so
no FP16 code is written by hand.

Knob values of precision_reduce:
  0  exact FP32 stage
  1  FP16 everywhere inside the stage (weights, activations, accumulation)
  2  FP16 weights and activations, FP32 accumulation in the convolutions

For comparison it also runs the hand-written FP16 stage from run_knob.py
("manual"), which should behave like knob 1.

Needs an approx-opt built with approxmlir/patches/precision_reduce.patch
(build_approxmlir.sh applies it). Run from the repository root:

    export APPROX_OPT_ML=$WORK/approxMLIR/build/bin/approx-opt
    python approxmlir/run_precision_reduce.py --stage 3 --device cpu

Output change is measured against knob 0 on one image. It is not F1.
"""

import argparse
import re
from pathlib import Path

import approx_runtime
import numpy as np

from dbnet_jax import load_weights
from iree_utils import compare, compile_and_load, export_mlir, time_function
from run_knob import build_annotated_mlir, model_with_named_stage

ROOT = Path(__file__).resolve().parents[1]


def annotations(name, knob_value):
    """ApproxMLIR annotations for a static precision_reduce on `name`.

    approx_runtime's StaticTransform only accepts the three upstream
    transform types, so the annotation text is written here directly. It is
    the same text approx_runtime writes for func_substitute.
    """
    return f"""
  "approx.util.annotation.convert_to_call"() <{{func_name = "{name}"}}> : () -> ()
  "approx.util.annotation.knob"() <{{func_name = "{name}"}}> : () -> ()
  "approx.util.annotation.transform"() <{{func_name = "{name}", transform_type = "precision_reduce", knob_val = {knob_value} : i32}}> : () -> ()
"""


def build_precision_reduce_mlir(image, weights, number, knob_value):
    name = f"stage{number}"
    mlir = export_mlir(model_with_named_stage(weights, number), image)
    if f"@{name}(" not in mlir:
        raise RuntimeError(f"JAX did not keep {name} as a separate function")
    return approx_runtime.inject_annotations_text(mlir, annotations(name, knob_value))


def f16_ops(mlir, name):
    """Count FP16 tensor types inside the generated function, as a sanity check."""
    match = re.search(rf"func\.func private @{name}\(.*?\n  \}}", mlir, re.DOTALL)
    return match.group(0).count("xf16>") if match else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4], default=3)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cuda-target", default="sm_80")
    parser.add_argument("--weights", default=ROOT / "models/dbnet_resnet18_weights.npz")
    parser.add_argument("--input", default=ROOT / "models/input_img5.npy")
    parser.add_argument("--save-mlir", action="store_true")
    args = parser.parse_args()

    weights = load_weights(args.weights)
    x = np.load(args.input)
    name = f"stage{args.stage}"
    print(f"Input {x.shape}, device {args.device}, stage {args.stage}")
    print(
        f"{'variant':>8} {'latency ms':>11} {'speedup':>8} {'max diff':>9} "
        f"{'pixels changed':>15}  f16 types in generated function"
    )

    variants = [("knob 0", 0), ("knob 1", 1), ("knob 2", 2), ("manual", None)]
    reference = reference_ms = None
    for label, knob_value in variants:
        if knob_value is None:
            annotated = build_annotated_mlir(x, weights, args.stage, 1)
        else:
            annotated = build_precision_reduce_mlir(x, weights, args.stage, knob_value)
        transformed = approx_runtime.compile(annotated)

        if args.save_mlir:
            tag = label.replace(" ", "")
            Path(f"{name}_{tag}_before.mlir").write_text(annotated)
            Path(f"{name}_{tag}_after.mlir").write_text(transformed)

        generated = f"approx_{name}_fp16_k{knob_value}"
        if knob_value:
            if f"call @{generated}(" not in transformed:
                raise RuntimeError(f"approx-opt did not redirect {name} to {generated}")
            count = str(f16_ops(transformed, generated))
        else:
            count = "-"

        run = compile_and_load(transformed, args.device, args.cuda_target)
        output, latency = time_function(run, x)
        if reference is None:
            reference, reference_ms = output, latency
        difference, changed = compare(output, reference)
        print(
            f"{label:>8} {latency:11.2f} {reference_ms / latency:7.2f}x "
            f"{difference:9.2e} {changed:14.3f}%  {count}",
            flush=True,
        )


if __name__ == "__main__":
    main()
