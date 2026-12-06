"""Lower selected profiled 3x3 convolutions from the Pixel knob-0 export to FP32 GEMMs."""
import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Region:
    channels: int
    filters: int
    height: int
    width: int
    sites: tuple


REGIONS = {
    "neck-head": Region(256, 64, 48, 80, (
        ("%129", "%128", "%cst_51"),
        ("%146", "%145", "%cst_55"),
    )),
    "stage4": Region(512, 512, 6, 10, (
        ("%82", "%81", "%cst_35"),
        ("%95", "%94", "%cst_41"),
        ("%102", "%101", "%cst_44"),
    )),
}


def tensor(*dimensions):
    return "tensor<" + "x".join(map(str, dimensions)) + "xf32>"


def original_line(result, image, weight, region):
    c, f, h, w = region.channels, region.filters, region.height, region.width
    return (
        f"    {result} = stablehlo.convolution({image}, {weight}) "
        "dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], "
        "window = {pad = [[1, 1], [1, 1]], stride = [1, 1], "
        "lhs_dilate = [1, 1], rhs_dilate = [1, 1]} "
        "{batch_group_count = 1 : i64, feature_group_count = 1 : i64} : "
        f"({tensor(1,c,h,w)}, {tensor(f,c,3,3)}) -> {tensor(1,f,h,w)}"
    )


def lowered_lines(result, image, weight, region):
    c, f, h, w = region.channels, region.filters, region.height, region.width
    image_type, padded_type = tensor(1,c,h,w), tensor(1,c,h+2,w+2)
    slice_type, patch_type = tensor(c,1,h,w), tensor(c,9,h,w)
    matrix_type, filters_type = tensor(c*9,h*w), tensor(f,c*9)
    prefix = f"%c521_gemm_{result[1:]}_"
    zero, padded = prefix + "zero", prefix + "padded"
    lines = [
        f"    {zero} = stablehlo.constant dense<0.0> : tensor<f32>",
        f"    {padded} = stablehlo.pad {image}, {zero}, low = [0, 0, 1, 1], "
        f"high = [0, 0, 1, 1], interior = [0, 0, 0, 0] : "
        f"({image_type}, tensor<f32>) -> {padded_type}",
    ]
    columns = []
    # Match the flattened filter's contraction order: channel, kernel_y, kernel_x.
    for y in range(3):
        for x in range(3):
            plane = f"{prefix}plane_{y}_{x}"
            column = f"{prefix}column_{y}_{x}"
            lines.append(
                f"    {plane} = stablehlo.slice {padded} [0:1, 0:{c}, {y}:{y+h}, {x}:{x+w}] "
                f": ({padded_type}) -> {image_type}"
            )
            lines.append(f"    {column} = stablehlo.reshape {plane} : ({image_type}) -> {slice_type}")
            columns.append(column)
    patches, matrix = prefix + "patches", prefix + "matrix"
    filters, product = prefix + "filters", prefix + "product"
    lines.extend([
        f"    {patches} = stablehlo.concatenate {', '.join(columns)}, dim = 1 "
        f": ({', '.join([slice_type] * 9)}) -> {patch_type}",
        f"    {matrix} = stablehlo.reshape {patches} : ({patch_type}) -> {matrix_type}",
        f"    {filters} = stablehlo.reshape {weight} : ({tensor(f,c,3,3)}) -> {filters_type}",
        f"    {product} = stablehlo.dot_general {filters}, {matrix}, contracting_dims = [1] x [0] "
        f": ({filters_type}, {matrix_type}) -> {tensor(f,h*w)}",
        f"    {result} = stablehlo.reshape {product} : ({tensor(f,h*w)}) -> {tensor(1,f,h,w)}",
    ])
    return "\n".join(lines)


def rewrite(source, region):
    for site in region.sites:
        original = original_line(*site, region) + "\n"
        if source.count(original) != 1:
            raise ValueError(f"expected the traced convolution {site[0]} exactly once")
        source = source.replace(original, lowered_lines(*site, region) + "\n")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--region", choices=REGIONS, default="neck-head")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("use a separate output file")
    region = REGIONS[args.region]
    transformed = rewrite(args.input.read_text(), region)
    with args.output.open("x") as output:
        output.write(transformed)
    print(f"Rewrote {len(region.sites)} {args.region} convolutions: " +
          ", ".join(result for result, _, _ in region.sites))


if __name__ == "__main__":
    main()
