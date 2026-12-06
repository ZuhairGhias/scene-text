"""Rebuild FP32 DBNet experiments from the original, unmodified Pixel export."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

SOURCE_SHA = "14b5aa24ab4d3a4bf5bfac9bc133ac3f549e8d6e80d5f43aa37a1beeb3050627"
SCRIPTS = Path(__file__).resolve().parent
GRAPH_STEPS = {
    "stock": [],
    "stage4": [("conv_gemm.py", ["--region", "stage4"])],
    "gemm": [("conv_gemm.py", ["--region", "neck-head"])],
    "phase": [("phase_conv.py", [])],
}
GRAPH_STEPS["stage4-phase"] = GRAPH_STEPS["stage4"] + GRAPH_STEPS["phase"]
GRAPH_STEPS["combined"] = GRAPH_STEPS["gemm"] + GRAPH_STEPS["stage4-phase"]

# Each experiment specifies its StableHLO graph and extra IREE compiler flags.
# Host and Android use identical recipes, with platform-specific target flags.
O3 = ("--iree-opt-level=O3",)
PACKED = ("--iree-opt-data-tiling=true", "--iree-llvmcpu-enable-ukernels=mmt4d")
RECIPES = {graph: (graph, ()) for graph in GRAPH_STEPS}
RECIPES.update({
    "reassoc": ("stock", ("--iree-llvmcpu-reassociate-fp-reductions=true",)),
    "o3": ("stock", O3),
    "o3-phase": ("phase", O3),
    "o3-stage4": ("stage4", O3),
    "packed": ("stock", PACKED),
    "packed-stage4": ("stage4", PACKED),
    "packed-phase": ("phase", PACKED),
})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="a new or empty directory")
    parser.add_argument("--models", nargs="+", default=list(GRAPH_STEPS), choices=list(RECIPES))
    args = parser.parse_args()
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != SOURCE_SHA:
        parser.error("source must be the original CS 521 knob-0 FP32 mobile export")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("choose a new or empty directory to preserve existing measurements")
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {"stock": args.source}
    for name in dict.fromkeys(args.models):
        graph, compiler_flags = RECIPES[name]
        if graph not in sources:
            source = args.source
            steps = GRAPH_STEPS[graph]
            for i, (script, flags) in enumerate(steps):
                label = graph if i == len(steps) - 1 else f"{graph}-step-{i + 1}"
                next_source = args.output / f"{label}.mlir"
                subprocess.run([sys.executable, SCRIPTS / script, *flags, source, next_source], check=True)
                source = next_source
            sources[graph] = source
        subprocess.run([args.compiler, sources[graph], "--iree-hal-target-backends=llvm-cpu",
                        "--iree-llvmcpu-target-cpu=host", *compiler_flags, "-o",
                        args.output / f"{name}.vmfb"], check=True)


if __name__ == "__main__":
    main()
