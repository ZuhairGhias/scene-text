"""Swap one backbone stage for its FP16 version using ApproxMLIR.

ApproxMLIR's "function substitution" replaces a call to a function with a call
to a cheaper function named approx_<function>_<knob value>. Here the function
is one backbone stage and the cheaper version runs that stage in FP16.

For the chosen stage this script:
  1. exports DBNet with that stage kept as its own function, "stage<N>";
  2. adds the FP16 version as "approx_stage<N>_1";
  3. adds ApproxMLIR annotations and runs approx-opt with knob value 0
     (keep the exact stage) and 1 (use the FP16 stage);
  4. compiles both results with IREE, times them and compares the outputs.

Run from the repository root (APPROX_OPT_ML must point to approx-opt):

    python approxmlir/run_knob.py --stage 3 --device cuda

Output change is measured against the knob-0 output on one image. It is not
detection accuracy (F1).
"""

import argparse
import re
from pathlib import Path

import approx_runtime
import jax
import numpy as np
from approx_runtime.export import _extract_and_rename_func

from dbnet_jax import dbnet, load_weights, stage, stem
from iree_utils import compare, compile_and_load, export_mlir, fp16_stage, time_function

ROOT = Path(__file__).resolve().parents[1]


def model_with_named_stage(weights, number):
    """Return DBNet where stage `number` is a separate function in the MLIR.

    Wrapping the stage in its own jax.jit makes JAX export it as a function
    named after the Python function, with a call to it from the main model.
    ApproxMLIR needs that call so it has something to redirect.
    """

    def exact_stage(x):
        return stage(x, weights, number)

    exact_stage.__name__ = f"stage{number}"
    named_stage = jax.jit(exact_stage)

    def run_stage(x, weights, n):
        if n == number:
            return named_stage(x)
        return stage(x, weights, n)

    return lambda image: dbnet(image, weights, run_stage)


def stage_input(image, weights, number):
    """Compute the tensor that enters stage `number`, to know its shape."""
    x = stem(image, weights)
    for n in range(1, number):
        x = stage(x, weights, n)
    return np.asarray(x)


def build_annotated_mlir(image, weights, number, knob_value):
    """Build the MLIR module that approx-opt takes as input."""
    name = f"stage{number}"
    mlir = export_mlir(model_with_named_stage(weights, number), image)
    if f"@{name}(" not in mlir:
        raise RuntimeError(f"JAX did not keep {name} as a separate function")

    # Export the FP16 stage on its own, rename it to the name ApproxMLIR looks
    # for, and paste it into the main module right after the "module {" line.
    substitute = export_mlir(
        lambda x: fp16_stage(x, weights, number),
        stage_input(image, weights, number),
    )
    if substitute.count("func.func") != 1:
        raise RuntimeError("the FP16 stage must export as a single function")
    substitute = _extract_and_rename_func(substitute, f"approx_{name}_1")
    substitute = substitute.replace("func.func @", "func.func private @", 1)
    mlir = re.sub(
        r"(module[^\n]*\{\n)",
        lambda match: match.group(1) + substitute + "\n",
        mlir,
        count=1,
    )

    # The annotation tells ApproxMLIR which function is the knob and which
    # value to use. A static transform means the value is fixed at compile
    # time (no runtime decision).
    config = {
        "static_transform": approx_runtime.StaticTransform(
            transform_type="func_substitute",
            knob_val=knob_value,
            approx_kernel=fp16_stage,
        )
    }
    return approx_runtime.inject_annotations(mlir, name, config)


def redirect_without_approx_opt(mlir, number, knob_value):
    """Do by hand what approx-opt does, for machines that do not have it.

    Removes the annotations and, for knob value 1, points the call at the
    FP16 function. Use only to check the rest of this script.
    """
    mlir = re.sub(
        r'\s*"approx\.util\.annotation\.[^"]+"\(\) <\{.*?\}> : \(\) -> \(\)',
        "",
        mlir,
        flags=re.DOTALL,
    )
    if knob_value == 1:
        mlir = mlir.replace(f"call @stage{number}(", f"call @approx_stage{number}_1(")
    return mlir


def called_stage_functions(mlir, number):
    """List the stage functions that the transformed module still calls."""
    return sorted(set(re.findall(rf"call @(\w*stage{number}\w*)\(", mlir)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4], default=3)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--cuda-target", default="sm_80")
    parser.add_argument("--weights", default=ROOT / "models/dbnet_resnet18_weights.npz")
    parser.add_argument("--input", default=ROOT / "models/input_img5.npy")
    parser.add_argument(
        "--no-approx-opt",
        action="store_true",
        help="redirect the call by hand instead of running approx-opt",
    )
    parser.add_argument(
        "--save-mlir",
        action="store_true",
        help="save the MLIR before and after approx-opt",
    )
    args = parser.parse_args()

    weights = load_weights(args.weights)
    x = np.load(args.input)

    tool = "by hand (no approx-opt)" if args.no_approx_opt else "approx-opt"
    print(
        f"Input {x.shape}, device {args.device}, stage {args.stage}, swap done {tool}"
    )
    print(
        f"{'knob':>4} {'latency ms':>11} {'speedup':>8} {'max diff':>9} "
        f"{'pixels changed':>15}  calls"
    )

    reference = None
    reference_ms = None
    for knob_value in (0, 1):
        annotated = build_annotated_mlir(x, weights, args.stage, knob_value)
        if args.no_approx_opt:
            transformed = redirect_without_approx_opt(annotated, args.stage, knob_value)
        else:
            transformed = approx_runtime.compile(annotated)

        if args.save_mlir:
            prefix = f"stage{args.stage}_knob{knob_value}"
            Path(f"{prefix}_before.mlir").write_text(annotated)
            Path(f"{prefix}_after.mlir").write_text(transformed)

        run = compile_and_load(transformed, args.device, args.cuda_target)
        output, latency = time_function(run, x)

        if reference is None:  # knob 0 is the exact model
            reference, reference_ms = output, latency

        difference, changed = compare(output, reference)
        calls = ", ".join(called_stage_functions(transformed, args.stage))
        print(
            f"{knob_value:>4} {latency:11.2f} {reference_ms / latency:7.2f}x "
            f"{difference:9.2e} {changed:14.3f}%  {calls}",
            flush=True,
        )


if __name__ == "__main__":
    main()
