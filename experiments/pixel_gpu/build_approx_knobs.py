"""Outline the two matching DBNet convolutions, apply ApproxMLIR knobs, and compile Vulkan."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from legalize_grid import grids_in_vm, remap

REBUILT_HASH = "d8ddc513cd9ba172125175fc4f844bc67dc4c929c7f6e987e78bbeb7be7abfcc"
MODEL_HASH = "14b5aa24ab4d3a4bf5bfac9bc133ac3f549e8d6e80d5f43aa37a1beeb3050627"
SITES = {"neck": "%129", "head": "%146"}
A = "tensor<1x256x48x80xf32>"
B = "tensor<64x256x3x3xf32>"
C = "tensor<1x64x48x80xf32>"
PIPELINE = ["pre-emit-transform", "emit-approx", "emit-management", "config-approx",
            "transform-approx", "finalize-approx", "legalize-to-stablehlo"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def annotated(source, selected, half_sum=False, sites=SITES):
    definitions = []
    for site, value in sites.items():
        name = f"{site}_conv"
        signature = f"({A}, {B}) -> {C}"
        match, = re.finditer(
            rf"^    {value} = stablehlo\.convolution\((%\w+), (%\w+)\)([^\n]+?) : {re.escape(signature)}$",
            source, re.MULTILINE)
        lhs, rhs, attributes = match.groups()
        source = source[:match.start()] + f"    {value} = func.call @{name}({lhs}, {rhs}) : {signature}" + source[match.end():]
        enabled = 2 if half_sum and site in selected else int(site in selected)
        for tag in ("convert_to_call", "knob", "transform"):
            fields = f'func_name = "{name}"'
            if tag == "transform":
                fields += f', transform_type = "func_substitute", knob_val = {enabled} : i32'
            definitions.append(f'  "approx.util.annotation.{tag}"() <{{{fields}}}> : () -> ()')
        for level in range(3 if half_sum else 2):
            mixed = level > 0
            symbol = f"approx_{name}_{level}" if mixed else name
            definitions.append(f"  func.func private @{symbol}(%x: {A}, %w: {B}) -> {C} {{")
            at, bt = A, B
            operands = "%x, %w"
            if mixed:
                at, bt = A.replace("f32", "f16"), B.replace("f32", "f16")
                definitions.extend([f"    %hx = stablehlo.convert %x : ({A}) -> {at}",
                                    f"    %hw = stablehlo.convert %w : ({B}) -> {bt}"])
                operands = "%hx, %hw"
            result_type = C.replace("f32", "f16") if level == 2 else C
            result = "%yh" if level == 2 else "%y"
            definitions.append(f"    {result} = stablehlo.convolution({operands}){attributes} : ({at}, {bt}) -> {result_type}")
            if level == 2:
                definitions.append(f"    %y = stablehlo.convert %yh : ({result_type}) -> {C}")
            definitions.extend([f"    func.return %y : {C}", "  }"])
    header, rest = source.split("\n", 1)
    return "\n".join([header, *definitions, rest])


def build(args):
    source_hash = sha(args.model)
    if source_hash not in (MODEL_HASH, REBUILT_HASH):
        raise ValueError("This experiment requires the pinned 320x192 FP32 DBNet export.")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    selected = set(SITES) if args.variant in ("both", "both-half") else {args.variant} & SITES.keys()
    annotated_path = out / "annotated.mlir"
    sites = {"neck": "%163", "head": "%180"} if source_hash == REBUILT_HASH else SITES
    annotated_path.write_text(annotated(args.model.read_text(), selected, args.variant == "both-half", sites))
    transformed = out / "transformed.mlir"
    commands = []
    def run(argv, log, stdout=None):
        cmd = list(map(str, argv))
        commands.append(cmd)
        with (out / log).open("w") as errors:
            subprocess.run(cmd, stderr=errors, stdout=stdout, check=True)
    run([args.approx, annotated_path, *["--" + p for p in PIPELINE], "-o", transformed], "approx.log")
    calls = re.findall(r"\bcall @([\w]+)\(", transformed.read_text())
    for site in SITES:
        # The pass emits a wrapper that calls either __internal_<name> or approx_<name>_1.
        level = 2 if args.variant == "both-half" else 1
        expected = f"approx_{site}_conv_{level}" if site in selected else f"__internal_{site}_conv"
        if expected not in calls:
            raise ValueError(f"Expected {expected} in the transformed call graph: {calls}")
    flags = ["--iree-hal-target-backends=vulkan-spirv", "--iree-global-opt-use-im2col-for-convs"]
    global_ir = out / "global.mlir"
    run([args.iree, transformed, *flags, "--compile-to=global-optimization", "-o", global_ir], "global.log")
    ir = global_ir.read_text()
    capability = "compute = fp32|int32, storage = b32,"
    if ir.count(capability) != 1:
        raise ValueError("Unrecognized Vulkan target capabilities.")
    global_ir.write_text(ir.replace(capability, "compute = fp16|fp32|int32, storage = b16|b32,"))
    targets = out / "targets.mlir"
    run([args.iree, global_ir, *flags, "--compile-from=global-optimization", "--compile-to=executable-targets",
         "-o", targets], "targets.log")
    bounded, changes = remap(targets.read_text())
    portable = out / "portable.mlir"
    portable.write_text(bounded)
    model = out / "dbnet.vmfb"
    run([args.iree, portable, *flags, "--compile-from=executable-targets",
         f"--iree-hal-dump-executable-binaries-to={out / 'shaders'}", "-o", model], "link.log")
    disasm = out / "module.dis"
    with disasm.open("w") as stream:
        run([args.iree.with_name("iree-dump-module"), "--output=disassembly", model], "dump.log", stream)
    grids = grids_in_vm(disasm)
    if not grids or any(min(e["grid"]) < 1 or max(e["grid"]) > 65535 for e in grids):
        raise ValueError("Illegal or unverified Vulkan dispatch grid")
    rec = {"variant": args.variant, "selected": sorted(selected), "input_sha256": source_hash,
           "approx_sha256": sha(args.approx), "module_sha256": sha(model), "calls": calls,
           "transformed_sha256": sha(transformed), "remapped_grids": changes, "dispatches": len(grids),
           "max_binding_bytes": max(n for e in grids for n in e["binding_sizes"]),
           "commands": commands}
    (out / "build.json").write_text(json.dumps(rec, indent=2))
    print(args.variant, model, rec["module_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "approx", "iree", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--variant", choices=["control", "neck", "head", "both", "both-half"], required=True)
    build(parser.parse_args())
