"""Time every compiled IREE kernel ("dispatch") in the FP32 and FP16 versions (S3).

Answers *where* the FP16 time goes: in the FP16 convolutions themselves, or in
the FP32<->FP16 conversions and data movement around them.

Two modes:

    --stage N        profile one backbone stage on its own (input = that
                     stage's real input on img_5), FP32 vs FP16
    --config 0010    profile the whole detector, all-FP32 vs this choice
                     (same 4-digit format as run_precision.py)

Run from the repository root after check_jax_port.py:

    uv run --locked python approxmlir/profile_dispatches.py --stage 3 --device cpu
    uv run --locked python approxmlir/profile_dispatches.py --stage 3 --device cuda --cuda-target sm_89
    # Arm CPU (GH200, phone-like): ask LLVM for the FP16 arithmetic extension
    uv run --locked python approxmlir/profile_dispatches.py --stage 3 --device cpu --cpu-features +fullfp16

Per-kernel times come from IREE's HAL profiler (`--device_profiling_mode`,
read back with `iree-profile`). On the CPU it records host execution of each
dispatch; on CUDA it records device-timestamped dispatch events. The whole-call
latency is measured separately, without profiling, so it is not inflated.

Writes results/profile_<mode>_<device>/summary.md and summary.json.
"""

import argparse
import json
import os
import csv
import io
import platform
import re
import shutil
import subprocess
from pathlib import Path

import iree._runtime_libs
import iree.compiler.tools.binaries
import numpy as np

from dbnet_jax import dbnet, load_weights, stage, stem
from iree_utils import export_mlir, fp16_stage

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_TOOLS = Path(iree._runtime_libs.__file__).parent


# ---------------------------------------------------------------- building
def stage_input(image, weights, number):
    """The real tensor that enters backbone stage `number` for this image."""
    x = stem(image, weights)
    for n in range(1, number):
        x = stage(x, weights, n)
    return np.asarray(x)


def model_for(config, weights):
    """Whole DBNet with the stages marked 1 in `config` running in FP16."""

    def run_stage(x, weights, number):
        if config[number - 1] == "1":
            return fp16_stage(x, weights, number)
        return stage(x, weights, number)

    return lambda image: dbnet(image, weights, run_stage)


def variants(args, weights, image):
    """Return [(label, jax function, example input)] for FP32 and FP16."""
    if args.stage:
        x = stage_input(image, weights, args.stage)
        return [
            ("fp32", lambda a: stage(a, weights, args.stage), x),
            ("fp16", lambda a: fp16_stage(a, weights, args.stage), x),
        ]
    return [
        ("fp32", model_for("0000", weights), image),
        (f"fp16_{args.config}", model_for(args.config, weights), image),
    ]


def compile_flags(args):
    if args.device == "cuda":
        return ["--iree-hal-target-device=cuda", f"--iree-cuda-target={args.cuda_target}"]
    flags = [
        "--iree-hal-target-device=local",
        "--iree-hal-local-target-device-backends=llvm-cpu",
        "--iree-llvmcpu-target-cpu=host",
    ]
    if args.cpu_features:
        flags.append(f"--iree-llvmcpu-target-cpu-features={args.cpu_features}")
    return flags


def compile_vmfb(mlir_path, vmfb_path, args):
    tool = iree.compiler.tools.binaries.find_tool("iree-compile")
    command = [tool, str(mlir_path), "-o", str(vmfb_path),
               "--iree-input-type=stablehlo", *compile_flags(args)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"iree-compile failed for {mlir_path}:\n{result.stderr[-2000:]}")


# ---------------------------------------------------------------- running
def benchmark_command(vmfb, input_npy, args, extra=()):
    device = "cuda" if args.device == "cuda" else "local-task"
    command = [str(RUNTIME_TOOLS / "iree-benchmark-module"), f"--module={vmfb}",
               f"--device={device}", "--function=main", f"--input=@{input_npy}", *extra]
    if args.device == "cuda":
        # Same reason as iree_utils: async allocations fail intermittently on WSL.
        command.append("--cuda_async_allocations=false")
    return command


def whole_call_ms(vmfb, input_npy, args):
    """Median latency of one full call, measured without profiling."""
    command = benchmark_command(vmfb, input_npy, args, [
        "--benchmark_format=json", f"--benchmark_repetitions={args.repetitions}",
        "--benchmark_report_aggregates_only=true"])
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"iree-benchmark-module failed:\n{result.stderr[-2000:]}")
    report = json.loads(result.stdout[result.stdout.index("{"):])
    for entry in report["benchmarks"]:
        if entry.get("aggregate_name") == "median":
            scale = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}[entry["time_unit"]]
            return entry["real_time"] * scale
    raise SystemExit("no median in benchmark output")


def profile_dispatches(vmfb, input_npy, workdir, args):
    """Per-dispatch average time (ms per call), from IREE's HAL profiler."""
    mode = "dispatch-events" if args.device == "cuda" else "host-execution"
    bundle = workdir / f"{vmfb.stem}.ireeprof"
    command = benchmark_command(vmfb, input_npy, args, [
        "--benchmark_repetitions=1",
        f"--device_profiling_mode={mode},executable-metadata",
        f"--device_profiling_output={bundle}"])
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not bundle.exists():
        print(f"  profiling ({mode}) failed: {(result.stderr.strip().splitlines() or ['?'])[-1]}")
        if args.device == "cuda":
            return profile_with_nsys(vmfb, input_npy, workdir, args)
        return []

    report = subprocess.run(
        [str(RUNTIME_TOOLS / "iree-profile"), "dispatch", "--format=jsonl", str(bundle)],
        capture_output=True, text=True)
    groups = []
    for line in report.stdout.splitlines():
        record = json.loads(line)
        if record.get("type") in ("host_dispatch_group", "dispatch_group") and record.get("valid"):
            groups.append({"name": record["key"], "count": record["valid"],
                           "avg_ms": record["avg_ns"] / 1e6})
    if not groups:
        print(f"  profiling ({mode}) recorded no dispatches on this device")
    return groups


def profile_with_nsys(vmfb, input_npy, workdir, args):
    """CUDA fallback: IREE 3.13's CUDA HAL has no native profiler, so time the
    kernels with Nsight Systems (nsys) instead. Kernel names are the same
    dispatch names IREE uses on the CPU."""
    nsys = shutil.which("nsys")
    if not nsys:
        print("  nsys not found: install Nsight Systems (or run on the GH200, which has it)"
              " to get per-kernel CUDA times")
        return []
    report = workdir / f"{vmfb.stem}_nsys"
    command = [nsys, "profile", "--trace=cuda", "--force-overwrite=true",
               f"--output={report}",
               *benchmark_command(vmfb, input_npy, args, ["--benchmark_repetitions=1"])]
    result = subprocess.run(command, capture_output=True, text=True)
    rep = Path(f"{report}.nsys-rep")
    if result.returncode != 0 or not rep.exists():
        print(f"  nsys profile failed: {(result.stderr.strip().splitlines() or ['?'])[-1]}")
        return []
    stats = subprocess.run([nsys, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
                            "--output", "-", str(rep)], capture_output=True, text=True)
    text = stats.stdout
    start = text.find('"Time')
    if start < 0:
        start = text.find("Time")
    if start < 0:
        print("  nsys stats returned no kernel table")
        return []
    groups = []
    for row in csv.DictReader(io.StringIO(text[start:])):
        name, count, avg = row.get("Name"), row.get("Instances"), row.get("Avg (ns)")
        if name and count and avg:
            groups.append({"name": name, "count": int(float(count)),
                           "avg_ms": float(avg) / 1e6})
    print(f"  per-kernel CUDA times from nsys ({len(groups)} kernels)")
    return groups


# ---------------------------------------------------------------- reporting
def classify(name):
    """Label a dispatch from the name IREE gives it, e.g.
    main_dispatch_3_conv_8x12x256x3x3x128_f16 -> ("conv", "f16")."""
    match = re.search(r"_dispatch_\d+_(.*)$", name)
    body = match.group(1) if match else name
    dtype = body.rsplit("_", 1)[-1] if re.search(r"_(f16|f32|bf16|i\d+|f32xf16|f16xf32)$", body) else ""
    if "f32xf16" in body or "f16xf32" in body:
        return "precision cast", dtype
    for kind in ("conv", "matmul", "elementwise", "transpose", "memcpy", "pooling",
                 "reduction", "generic", "pack", "unpack"):
        if kind in body:
            return {"matmul": "conv/matmul", "conv": "conv/matmul",
                    "memcpy": "copy/transpose", "transpose": "copy/transpose",
                    "pack": "copy/transpose", "unpack": "copy/transpose"}.get(kind, kind), dtype
    return "other", dtype


def summarize(groups):
    totals = {}
    for g in groups:
        kind, _ = classify(g["name"])
        totals[kind] = totals.get(kind, 0.0) + g["avg_ms"] * g["count_per_call"]
    return totals


def cpu_fp16_support():
    """Does this CPU have FP16 arithmetic? (x86: avx512fp16, Arm: fphp/asimdhp)."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return "unknown"
    flags = set(re.findall(r"[\w.]+", " ".join(
        line.split(":", 1)[1] for line in text.splitlines()
        if line.startswith(("flags", "Features")) and ":" in line)))
    if {"fphp", "asimdhp"} & flags:
        return "yes (Arm fphp/asimdhp)"
    if {"avx512fp16", "avx512_fp16"} & flags:  # Linux spells it avx512_fp16
        return "yes (x86 avx512fp16)"
    if "f16c" in flags:
        return "conversions only (x86 f16c, no FP16 arithmetic)"
    return "no"


def main():
    parser = argparse.ArgumentParser()
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--stage", type=int, choices=[1, 2, 3, 4])
    which.add_argument("--config", help="4 digits, e.g. 0010 (whole detector)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cuda-target", default="sm_80")
    parser.add_argument("--cpu-features", default="",
                        help="extra LLVM CPU features, e.g. +fullfp16 on Arm")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--weights", default=ROOT / "models/dbnet_resnet18_weights.npz")
    parser.add_argument("--input", default=ROOT / "models/input_img5.npy")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.config and not re.fullmatch(r"[01]{4}", args.config):
        parser.error("--config must be 4 digits of 0/1")

    mode = f"stage{args.stage}" if args.stage else f"config{args.config}"
    tag = args.device + (args.cpu_features.replace("+", "_") if args.cpu_features else "")
    workdir = Path(args.out or ROOT / "results" / f"profile_{mode}_{tag}")
    workdir.mkdir(parents=True, exist_ok=True)

    weights = load_weights(args.weights)
    image = np.load(args.input)
    print(f"{mode} on {args.device} ({platform.machine()}), "
          f"CPU FP16 arithmetic: {cpu_fp16_support()}")

    runs = {}
    for label, fn, x in variants(args, weights, image):
        input_npy = workdir / f"{label}_input.npy"
        np.save(input_npy, x)
        mlir = workdir / f"{label}.mlir"
        mlir.write_text(export_mlir(fn, x))
        vmfb = workdir / f"{label}.vmfb"
        compile_vmfb(mlir, vmfb, args)

        latency = whole_call_ms(vmfb, input_npy, args)
        groups = profile_dispatches(vmfb, input_npy, workdir, args)
        # Profiling covers several calls; convert counts to "per call".
        calls = max((g["count"] for g in groups), default=1)
        for g in groups:
            g["count_per_call"] = round(g["count"] / calls) or 1
        runs[label] = {"latency_ms": latency, "dispatches": groups,
                       "by_kind_ms": summarize(groups)}
        print(f"  {label}: {latency:.2f} ms per call, {len(groups)} kernels profiled")

    # ---- report
    labels = list(runs)
    base, other = runs[labels[0]], runs[labels[1]]
    kinds = sorted(set(base["by_kind_ms"]) | set(other["by_kind_ms"]),
                   key=lambda k: -(base["by_kind_ms"].get(k, 0) + other["by_kind_ms"].get(k, 0)))
    lines = [
        f"# Dispatch profile: {mode}, {args.device}",
        "",
        f"Machine: {platform.machine()}, CPU FP16 arithmetic: {cpu_fp16_support()}. "
        f"Compile flags: `{' '.join(compile_flags(args))}`.",
        "",
        f"Whole call (median of {args.repetitions}, no profiling): "
        f"{labels[0]} {base['latency_ms']:.2f} ms, {labels[1]} {other['latency_ms']:.2f} ms "
        f"({base['latency_ms'] / other['latency_ms']:.2f}x).",
        "",
    ]
    if not kinds:
        lines += ["No per-kernel times on this device (see the messages above); "
                  "only the whole-call latency is available."]
    else:
        lines += [
            "## Kernel time by kind (ms per call, from the profiler)",
            "",
            f"| Kind | {labels[0]} | {labels[1]} | Difference |",
            "| --- | ---: | ---: | ---: |",
        ]
    for kind in kinds:
        a, b = base["by_kind_ms"].get(kind, 0.0), other["by_kind_ms"].get(kind, 0.0)
        lines.append(f"| {kind} | {a:.3f} | {b:.3f} | {b - a:+.3f} |")
    total_a, total_b = sum(base["by_kind_ms"].values()), sum(other["by_kind_ms"].values())
    if kinds:
        lines.append(
            f"| **all kernels** | **{total_a:.3f}** | **{total_b:.3f}** | **{total_b - total_a:+.3f}** |")
    for label in labels:
        lines += ["", f"## {label} kernels", "", "| Kernel | Kind | Type | Calls | Avg ms |",
                  "| --- | --- | --- | ---: | ---: |"]
        for g in sorted(runs[label]["dispatches"], key=lambda g: -g["avg_ms"] * g["count_per_call"]):
            kind, dtype = classify(g["name"])
            short = re.sub(r"^.*?_dispatch_", "dispatch_", g["name"])
            lines.append(f"| `{short}` | {kind} | {dtype} | {g['count_per_call']} | {g['avg_ms']:.3f} |")

    (workdir / "summary.md").write_text("\n".join(lines) + "\n")
    (workdir / "summary.json").write_text(json.dumps(
        {"mode": mode, "device": args.device, "machine": platform.machine(),
         "cpu_fp16": cpu_fp16_support(), "compile_flags": compile_flags(args), "runs": runs},
        indent=2))
    print()
    print("\n".join(lines[:lines.index(f"## {labels[0]} kernels") - 1]))
    print(f"\nFull report: {workdir / 'summary.md'}")


if __name__ == "__main__":
    main()
