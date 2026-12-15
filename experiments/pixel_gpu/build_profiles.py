"""Compile the DBNet stage exports from PR #11 for the Pixel Vulkan study."""
import argparse
from hashlib import file_digest
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from legalize_grid import remap, validate_module
from phase_conv import rewrite

FEATURES = "spirv:v1.3,cap:Shader,cap:Float16,cap:StorageBuffer16BitAccess,ext:SPV_KHR_16bit_storage"
IM2COL = "--iree-global-opt-use-im2col-for-convs"
VULKAN = "--iree-hal-target-backends=vulkan-spirv"


def target(profile):
    """Use the recorded limits. Subgroup size guides code generation, not the driver."""
    if profile == "android":
        width, threads, memory, count = 64, 128, 16384, 65535
    else:
        width, threads, memory, count = int(profile), 1024, 32768, 65536
    return (
        '--iree-hal-target-device=#hal.device.target<"vulkan", [#hal.executable.target<'
        '"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<'
        f'arch = "vp_android_baseline_2022", features = "{FEATURES}", '
        'wgp = <compute = fp32|fp16|int32, storage = b32|b16, subgroup = none, '
        f'subgroup_size_choices = [{width}], max_workgroup_sizes = [{threads}, {threads}, 64], '
        f'max_thread_count_per_workgroup = {threads}, max_workgroup_memory_bytes = {memory}, '
        f'max_workgroup_counts = [{count}, {count}, {count}]' + '>>}>]>'
    )


def split_stage4(text):
    """Materialize the last backbone conversion before the neck's transpose and matmul."""
    shape = "tensor<1x512x6x10xf32>"
    pattern = (r"(    (%\w+) = stablehlo.convert %\w+ : \(tensor<1x512x6x10xf16>\) -> "
               + shape + r"\n)    return \2 : " + shape)
    replacement = (r"\1    %after_cast = util.optimization_barrier \2 : " + shape
                   + "\n    return %after_cast : " + shape)
    result, count = re.subn(pattern, replacement, text)
    if count != 1:
        raise ValueError(f"Expected one Stage 4 output conversion, found {count}")
    return result


def cast(src, dst, shape, op):
    """Elementwise cast for the input or output of the demoted IREE module."""
    before, after = ("f32", "f16") if op == "truncf" else ("f16", "f32")
    rank = len(shape.split("x"))
    dims = ", ".join(f"d{i}" for i in range(rank))
    identity = f"affine_map<({dims}) -> ({dims})>"
    loops = ", ".join(['"parallel"'] * rank)
    return f"""    %{dst}_init = tensor.empty() : tensor<{shape}x{after}>
    %{dst} = linalg.generic {{indexing_maps = [{identity}, {identity}], iterator_types = [{loops}]}} ins(%{src} : tensor<{shape}x{before}>) outs(%{dst}_init : tensor<{shape}x{after}>) {{
    ^bb0(%value: {before}, %unused: {after}):
      %cast = arith.{op} %value : {before} to {after}
      linalg.yield %cast : {after}
    }} -> tensor<{shape}x{after}>
"""


def fp32_interface(text):
    # Keep both conversions inside the timed call. Only the public signature stays FP32.
    signature = "  util.func public @dbnet(%arg0: tensor<1x3x192x320xf16>) -> tensor<1x192x320xf16> {\n"
    result = re.findall(r"    util.return %(\w+) : tensor<1x192x320xf16>", text)
    if text.count(signature) != 1 or len(result) != 1:
        raise ValueError("Expected the 320 x 192 FP16 DBNet interface")
    entry = signature.replace("arg0", "image").replace("f16", "f32")
    text = text.replace(signature, entry + cast("image", "arg0", "1x3x192x320", "truncf"))
    return text.replace(
        f"    util.return %{result[0]} : tensor<1x192x320xf16>",
        cast(result[0], "map32", "1x192x320", "extf") + "    util.return %map32 : tensor<1x192x320xf32>",
    )


def shader_name(profile, precision, split):
    # IREE embeds this path in each VMFB. Keep the filenames from the timed builds.
    if split:
        prefix = "split" if profile == "late" else "pixel"
    elif profile == "late":
        return "bounded.mlir" if precision == "whole" else f"gpu-cap-{precision}.targets.mlir"
    else:
        prefix = "base" if profile == "android" else "sg" + profile
    return f"gpu-{prefix}-{precision}.mlir"


def build(stages, model, profile, precision, fused, work):
    code = "0000" if precision == "whole" else precision
    text = (stages / f"{code}.mlir").read_text().replace("func.func public @main(", "func.func public @dbnet(")
    split = code != "0000" and not fused
    if split:
        text = split_stage4(text)
    exported, source = work / "export.mlir", work / "direct.mlir"
    shader = work / shader_name(profile, precision, split)
    exported.write_text(text)
    rewrite(exported, source)

    def compile_to(src, dest, *flags):
        subprocess.run(["iree-compile", src, *flags, "-o", dest], check=True)

    start = []
    if precision == "whole":
        half = work / "half.mlir"
        compile_to(source, half, VULKAN, "--iree-vulkan-target-features=" + FEATURES, IM2COL,
                   "--iree-input-demote-f32-to-f16", "--compile-to=input")
        source.write_text(fp32_interface(half.read_text()))
        start = ["--compile-from=input"]

    # The earlier control added FP16 capabilities after forming the dispatches.
    if profile == "late":
        flags = [VULKAN, "--iree-vulkan-target-features=" + FEATURES]
        kernels = work / "kernels.mlir"
        compile_to(source, kernels, *flags, IM2COL, *start, "--compile-to=executable-sources")
        old = "compute = fp32|int32, storage = b32,"
        text = kernels.read_text()
        if old not in text:
            raise ValueError("Unrecognized Android Vulkan capabilities")
        kernels.write_text(text.replace(old, "compute = fp32|fp16|int32, storage = b32|b16,"))
        compile_to(kernels, shader, VULKAN, "--compile-from=executable-sources", "--compile-to=executable-targets")
    else:
        flags = [target(profile)]
        compile_to(source, shader, *flags, IM2COL, *start, "--compile-to=executable-targets")

    bounded, _ = remap(shader.read_text())
    shader.write_text(bounded)
    subprocess.run(["iree-compile", shader.name, *flags, "--compile-from=executable-targets",
                    "-o", model.resolve()], cwd=work, check=True)
    launches = validate_module("iree-compile", model)
    with model.open("rb") as stream:
        print(model, len(launches), "dispatches", file_digest(stream, "sha256").hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", type=Path, help="Directory from run_stacked.py --save-mlir")
    parser.add_argument("out", type=Path, help="Fresh output directory")
    parser.add_argument("--profile", choices=["android", "32", "64", "128", "late"], default="128")
    models = ["0000", "whole", "1111", "2222"]
    parser.add_argument("--models", nargs="+", choices=models, default=models)
    parser.add_argument("--fused", action="store_true", help="Diagnostic only: omit the Stage 4 barrier")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for name in args.models:
        with TemporaryDirectory() as work:
            build(args.stages, args.out / f"{name}.vmfb", args.profile, name, args.fused, Path(work))


if __name__ == "__main__":
    main()
