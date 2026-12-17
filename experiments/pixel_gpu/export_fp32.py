"""Export the repository's pretrained DBNet at the Pixel fixture shape."""
import argparse
from pathlib import Path
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "approxmlir"))
from dbnet_jax import dbnet, load_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="NPZ from approxmlir/convert_weights.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    weights = load_weights(args.weights)
    graph = jax.jit(lambda x: dbnet(x, weights)).lower(jax.ShapeDtypeStruct((1, 3, 192, 320), np.float32))
    args.output.write_text(str(graph.compiler_ir("stablehlo")).replace("func.func public @main(", "func.func public @dbnet("))
