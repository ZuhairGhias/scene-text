"""Lower DBNet's two non-overlapping 2x2 transpose convolutions to dense products.

The input IR uses NCHW/OIHW cross-correlation on a zero-dilated input. For
output phase (p,q), only filter element (1-p,1-q) sees a real input pixel.
Reorder the constant weights, multiply at the original resolution, then
interleave the four output phases. Bias/normalization stay at their original
uses. This narrow textual rewrite targets the course's static StableHLO export.
"""

import argparse
from pathlib import Path
import re


CONV = re.compile(
    r"(?P<indent>\s*)(?P<out>%\w+) = stablehlo\.convolution\("
    r"(?P<input>%\w+), (?P<weight>%\w+)\) dim_numbers = "
    r"\[b, f, 0, 1\]x\[o, i, 0, 1\]->\[b, f, 0, 1\], window = "
    r"\{(?P<window>[^}]+)\} \{batch_group_count = 1 : i64, "
    r"feature_group_count = 1 : i64(?:, precision_config = \[#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>\])?\} : \(tensor<1x(?P<ci>\d+)x"
    r"(?P<h>\d+)x(?P<w>\d+)xf32>, tensor<(?P<co>\d+)x(?P=ci)x2x2xf32>\)"
    r" -> tensor<1x(?P=co)x(?P<oh>\d+)x(?P<ow>\d+)xf32>"
)
WINDOW = {
    "pad = [[1, 1], [1, 1]]",
    "lhs_dilate = [2, 2]",
}
# StableHLO may omit these attributes when they have their default values.
DEFAULTS = {"stride = [1, 1]", "rhs_dilate = [1, 1]", "reverse = [false, false]"}


def tensor(*dims):
    return "tensor<" + "x".join(map(str, dims)) + "xf32>"


def lower(match):
    ci, co, h, w, oh, ow = (
        int(match[name]) for name in ("ci", "co", "h", "w", "oh", "ow")
    )
    if (oh, ow) != (h * 2, w * 2):
        raise ValueError(f"Unexpected doubled-spatial output at {match['out']}")

    out, x, weight = match["out"], match["input"], match["weight"]
    prefix = "%phase" + out[1:] + "_"
    positions, channels = h * w, co * 4
    operations = [
        f"{prefix}nhwc = stablehlo.transpose {x}, dims = [0, 2, 3, 1] : "
        f"({tensor(1, ci, h, w)}) -> {tensor(1, h, w, ci)}",
        f"{prefix}x = stablehlo.reshape {prefix}nhwc : "
        f"({tensor(1, h, w, ci)}) -> {tensor(positions, ci)}",
        f"{prefix}reversed = stablehlo.reverse {weight}, dims = [2, 3] : {tensor(co, ci, 2, 2)}",
        f"{prefix}iohw = stablehlo.transpose {prefix}reversed, dims = [1, 0, 2, 3] : "
        f"({tensor(co, ci, 2, 2)}) -> {tensor(ci, co, 2, 2)}",
        f"{prefix}w = stablehlo.reshape {prefix}iohw : "
        f"({tensor(ci, co, 2, 2)}) -> {tensor(ci, channels)}",
        f"{prefix}y = stablehlo.dot_general {prefix}x, {prefix}w, "
        f"contracting_dims = [1] x [0] : "
        f"({tensor(positions, ci)}, {tensor(ci, channels)}) -> {tensor(positions, channels)}",
        f"{prefix}phases = stablehlo.reshape {prefix}y : "
        f"({tensor(positions, channels)}) -> {tensor(1, h, w, co, 2, 2)}",
        f"{prefix}interleaved = stablehlo.transpose {prefix}phases, dims = [0, 3, 1, 4, 2, 5] : "
        f"({tensor(1, h, w, co, 2, 2)}) -> {tensor(1, co, h, 2, w, 2)}",
        f"{out} = stablehlo.reshape {prefix}interleaved : "
        f"({tensor(1, co, h, 2, w, 2)}) -> {tensor(1, co, oh, ow)}",
    ]
    return "".join(match["indent"] + op + "\n" for op in operations)


def rewrite(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ")
    count = 0
    with source.open(encoding="utf-8") as src:
        # Validate the source before opening an output. Constants often occupy
        # megabytes on one line, so match only convolution instructions.
        output = []
        for line in src:
            if "stablehlo.convolution(" in line and "lhs_dilate = [2, 2]" in line:
                match = CONV.fullmatch(line.rstrip())
                if match and set(re.split(r", (?=\w+ =)", match["window"])) - DEFAULTS == WINDOW:
                    line = lower(match)
                    count += 1
            output.append(line)
    if count != 2:
        raise ValueError(f"Expected both DBNet transpose convolutions, matched {count}")
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        stream.writelines(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    rewrite(args.source, args.destination)
