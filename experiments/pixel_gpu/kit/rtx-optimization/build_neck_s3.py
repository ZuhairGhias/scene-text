"""Build the CS 521 three-convolution stage-3 experiment from the existing FP32 model."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys



def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("conv_gemm", type=Path)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("cs521_conv_gemm", args.conv_gemm)
    helper = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = helper
    spec.loader.exec_module(helper)

    source = args.source.read_text()
    if sha(args.source) != "6284b00eadeb4d290dc8045d3f6f2d2bb694652e28953f5dbd5a17c9445f4eca":
        raise ValueError("Use the CS 521 neck + stage4 + head FP32 graph")
    for call in ("call @stage3(%73)", "call @__internal_stage3(%arg0)"):
        if source.count(call) != 1:
            raise ValueError(f"Expected one call in FP32 detector path: {call}")
    before, start, tail = source.partition("func.func private @__internal_stage3(")
    body, end, after = tail.partition("func.func private @stage3(")
    if not start or not end:
        raise ValueError("Missing FP32 implementation and dispatch wrapper")
    sites = (("%7", "%6", "%cst_3"), ("%20", "%19", "%cst_9"), ("%27", "%26", "%cst_12"))
    region = helper.Region(256, 256, 12, 20, sites)
    rewritten = helper.rewrite(body, region)
    if rewritten.count("stablehlo.dot_general") - body.count("stablehlo.dot_general") != len(sites):
        raise ValueError("Unexpected number of matmul replacements")
    if body.count("stablehlo.convolution") - rewritten.count("stablehlo.convolution") != len(sites):
        raise ValueError("Unexpected number of removed convolutions")

    target = args.output_dir / "neck-s3-stage4-phase.vmfb"
    evidence = args.output_dir / "neck-s3-build.json"
    if target.exists() or evidence.exists():
        raise FileExistsError("Choose an output directory without an earlier s3 experiment")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    flag = "--iree-hal-target-backends=vulkan-spirv"
    cached_source_dir = Path("/tmp/cs521-gpu-combined-v1")
    cached_source_dir.mkdir(exist_ok=True)
    mlir = cached_source_dir / "neck-s3-stage4-phase.mlir"
    text = before + start + rewritten + end + after
    if mlir.exists():
        if mlir.read_text() != text:
            raise ValueError("Cached source differs from the rewritten source")
    else:
        with mlir.open("x") as stream:
            stream.write(text)
    source_sha = sha(mlir)
    print(f"Source ready: {mlir}; SHA256 {source_sha}", flush=True)
    subprocess.run([args.compiler, mlir, flag, "-o", target], check=True)
    result = {
        "candidate": "neck-s3-stage4-phase",
        "comparison": "neck-stage4-phase with the same portable Vulkan target",
        "call_chain": ["dbnet", "stage3", "__internal_stage3"],
        "sites": sites,
        "method": "3x3 pad-1 stride-1 dense convolutions. Each learned 256x2304 filter matrix multiplies a zero-padded 2304x240 patch matrix. FP32 throughout.",
        "math": "Filter and patch rows flatten (input channel, kernel row, kernel column) in the same order. Pixel coordinate (y,x) is column y*20+x. Reshape back to NCHW. No trainable data or spatial coordinates change.",
        "source_sha256": sha(args.source),
        "rewritten_source_sha256": source_sha,
        "rewritten_source_file": str(mlir),
        "helper_sha256": sha(args.conv_gemm),
        "generator_sha256": sha(Path(__file__)),
        "module_sha256": sha(target),
        "compiler": subprocess.check_output([args.compiler, "--version"], text=True).strip(),
        "flags": [flag],
        "command": [sys.executable, *sys.argv]
    }
    evidence.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
