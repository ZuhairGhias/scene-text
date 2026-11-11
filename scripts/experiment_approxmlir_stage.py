"""Run and verify ApproxMLIR function substitution on pretrained DBNet layer3."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess
import sys

import numpy as np

from capture_stage_reference import sha256


CASES = {
    "stock": "__internal_stage3",
    "knob0": "__internal_stage3",
    "knob1": "approx_stage3_1",
}
CPU_TARGET_FLAGS = [
    "--iree-input-type=stablehlo",
    "--iree-hal-target-backends=llvm-cpu",
    "--iree-llvmcpu-target-cpu=host",
    "--iree-opt-level=O3",
]


def run_logged(command, log_path):
    command = list(map(str, command))
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {shlex.join(command)}\n")
        log.flush()
        try:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Command failed with exit {exc.returncode}: {log_path}") from exc


def verify_callee(module_path, expected):
    # The generated module has a single call, from the public stage3 wrapper.
    module = module_path.read_text(encoding="utf-8")
    callees = re.findall(r"\b(?:func\.)?call @(\w+)\(", module)
    if callees != [expected] or "approx.transform" in module:
        raise ValueError(f"{module_path}: expected lowered call @{expected}; found {callees}")


def metrics(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f"Wrong stage output: {actual.shape} {actual.dtype}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Non-finite stage output")
    delta = actual.astype(np.float64) - expected
    expected_norm = np.linalg.norm(expected.astype(np.float64))
    return {
        "max_abs": float(np.max(np.abs(delta))),
        "mean_abs": float(np.mean(np.abs(delta))),
        "relative_l2": float(np.linalg.norm(delta) / expected_norm) if expected_norm else None,
    }


def benchmark_ms(path):
    rows = json.loads(path.read_text(encoding="utf-8"))["benchmarks"]
    to_ms = {"ns": 1e-6, "us": 1e-3, "ms": 1, "s": 1e3}
    return [
        row["real_time"] * to_ms[row["time_unit"]]
        for row in rows
        if row.get("run_type") == "iteration"
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approx-opt", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.threads < 1 or args.repetitions < 1:
        parser.error("--threads and --repetitions must be positive")

    approx_opt = args.approx_opt.resolve(strict=True)
    tools = Path(sys.executable).parent
    input_path = args.reference / "stage_input.npy"
    expected_path = args.reference / "stage_output.npy"
    expected = np.load(expected_path, allow_pickle=False)
    reference = json.loads((args.reference / "reference.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True)
    run_logged([approx_opt, "--version"], args.output / "approx-opt-version.log")
    cases = {}
    outputs = {}
    modules = {}

    for name, expected_callee in CASES.items():
        source = args.export / f"{name}.mlir"
        lowered = source
        if name != "stock":
            lowered = args.output / f"{name}.mlir"
            run_logged(
                [approx_opt, source, "--transform-approx", "-o", lowered],
                args.output / f"{name}.approx.log",
            )
        verify_callee(lowered, expected_callee)
        module = args.output / f"{name}.vmfb"
        run_logged(
            [tools / "iree-compile", lowered, *CPU_TARGET_FLAGS, "-o", module],
            args.output / f"{name}.compile.log",
        )

        runtime_args = [
            f"--module={module}", "--device=local-task", "--function=stage3",
            f"--task_topology_group_count={args.threads}", f"--input=@{input_path}",
        ]
        actual_path = args.output / f"{name}.npy"
        run_logged(
            [tools / "iree-run-module", *runtime_args, f"--output=@{actual_path}"],
            args.output / f"{name}.run.log",
        )
        actual = np.load(actual_path, allow_pickle=False)
        outputs[name] = actual
        cases[name] = {"callee": expected_callee, "vs_pytorch_fp32": metrics(actual, expected)}
        if name in ("stock", "knob0"):
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
        modules[name] = runtime_args

    np.testing.assert_allclose(outputs["knob0"], outputs["stock"], rtol=1e-4, atol=1e-4)
    cases["knob1"]["vs_stock_iree_fp32"] = metrics(outputs["knob1"], outputs["stock"])

    for name, runtime_args in modules.items():
        raw = args.output / f"{name}.benchmark.json"
        run_logged(
            [tools / "iree-benchmark-module", *runtime_args, "--batch_size=1",
             "--benchmark_min_warmup_time=0.1", "--benchmark_min_time=0.2s",
             f"--benchmark_repetitions={args.repetitions}", "--benchmark_out_format=json",
             f"--benchmark_out={raw}"],
            args.output / f"{name}.benchmark.log",
        )
        times = benchmark_ms(raw)
        if len(times) != args.repetitions:
            raise ValueError(f"{raw}: expected {args.repetitions} timings, got {len(times)}")
        cases[name].update({"latency_ms": times, "median_ms": statistics.median(times)})

    summary = {
        "scope": "Isolated DBNet layer3; local CPU invocation only",
        "reference": reference,
        "stage_input_sha256": sha256(input_path),
        "stage_output_sha256": sha256(expected_path),
        "approx_opt": str(approx_opt),
        "approx_opt_sha256": sha256(approx_opt),
        "iree_compiler": version("iree-base-compiler"),
        "iree_runtime": version("iree-base-runtime"),
        "platform": platform.platform(),
        "compiler_flags": CPU_TARGET_FLAGS,
        "runtime_threads": args.threads,
        "repetitions": args.repetitions,
        "fp32_check": {"rtol": 1e-4, "atol": 1e-4},
        "cases": cases,
        "stock_over_knob1_speedup": cases["stock"]["median_ms"] / cases["knob1"]["median_ms"],
    }
    path = args.output / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, case in cases.items():
        print(f"{name}: @{case['callee']}, {case['median_ms']:.3f} ms median, "
              f"max error {case['vs_pytorch_fp32']['max_abs']:.6g} vs PyTorch")
    print(f"PASS: verified compiler rewrite and FP32 agreement; results in {path}")


if __name__ == "__main__":
    main()
