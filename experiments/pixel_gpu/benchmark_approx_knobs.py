"""Benchmark the compiled DBNet Vulkan variants at batch one using the same fixture."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess

import numpy as np

from repeat import retained_ms


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["models", "out"]:
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--tools", type=Path, help="Directory with host IREE CLIs")
    p.add_argument("--input", type=Path, help="Preprocessed ICDAR img_260 tensor")
    p.add_argument("--reference", type=Path, help="FP32 PyTorch output on img_260")
    p.add_argument("--kit", type=Path, help="Original archived experiment kit")
    p.add_argument("--device", required=True, help="Exact Vulkan device URI")
    p.add_argument("--include-half", action="store_true", help="also test FP16 convolution results at both sites")
    args = p.parse_args()
    if not args.kit and not all((args.tools, args.input, args.reference)):
        p.error("provide --tools, --input and --reference, or --kit")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    tools = args.tools or args.kit / "rtx-vulkan"
    fixture = args.input or args.kit / "pixel-next/large/input-320.f32"
    oracle = np.fromfile(args.reference or args.kit / "pixel-next/large/reference-320.f32", dtype="<f4")
    suffix = ".exe" if os.name == "nt" else ""
    run_module = tools / ("iree-run-module" + suffix)
    benchmark = tools / ("iree-benchmark-module" + suffix)
    info = subprocess.check_output([run_module, "--dump_devices=vulkan"], text=True)
    devices = info.split("--device=")[1:]
    device = next((d for d in devices if d.splitlines()[0].strip() == args.device), None)
    if not device or "type: cpu" in device:
        raise ValueError("Select a hardware GPU URI from iree-run-module --dump_devices=vulkan")
    (out / "device.txt").write_text(info)
    names = ["control", "neck", "head", "both"]
    if args.include_half:
        names.append("both-half")
    flags = {}
    report = {
        "device": args.device,
        "input_sha256": digest(fixture),
        "function": "dbnet",
        "shape": [1, 3, 192, 320],
        "protocol": (
            "Two counterbalanced cycles, one fresh process per model per round. "
            "Take the median of the last three of four 10-invocation means."
        ),
        "quality_fixture": {},
        "orders": [],
        "rounds_ms": [],
    }

    # Check every binary and the FP32 reference before starting the timed rounds.
    for name in names:
        model = args.models / f"{name}.vmfb"
        build = json.loads((args.models / f"{name}-build.json").read_text())
        if digest(model) != build["module_sha256"]:
            raise ValueError(f"Model hash mismatch: {name}")
        flags[name] = [
            f"--device={args.device}", f"--module={model}", "--function=dbnet",
            f"--input=1x3x192x320xf32=@{fixture}",
        ]
        output = out / f"{name}.f32"
        subprocess.run([run_module, *flags[name], f"--output=@{output}"], check=True)
        data = np.fromfile(output, dtype="<f4")
        if data.shape != (61440,) or not np.isfinite(data).all() or data.min() < 0 or data.max() > 1:
            raise ValueError(f"Invalid probability map: {name}")
        if name == "control":
            if not np.allclose(data, oracle, atol=1e-4, rtol=1e-4):
                raise ValueError("FP32 GPU control differs from PyTorch")
            ref = data
        report["quality_fixture"][name] = {
            "module_sha256": build["module_sha256"],
            "max_abs_vs_control": float(abs(data - ref).max()),
            "mask_flips": int(np.count_nonzero((data > .30) != (ref > .30))),
        }

    # Rotate the first cycle, then reverse its rounds and the order within each.
    base_order = [0, 1, 4, 2, 3] if args.include_half else [0, 1, 3, 2]
    shifts = [0, 2, 4, 1, 3] if args.include_half else [0, 2, 1, 3]
    cycle = [[names[(k + shift) % len(names)] for k in base_order] for shift in shifts]
    orders = cycle + [order[::-1] for order in reversed(cycle)]
    for i, order in enumerate(orders, 1):
        row = {}
        for name in order:
            raw = out / f"round-{i:02d}-{name}.json"
            subprocess.run([
                benchmark, *flags[name], "--batch_size=1", "--batch_concurrency=1",
                "--benchmark_min_time=10x", "--benchmark_repetitions=4",
                "--benchmark_out_format=json", f"--benchmark_out={raw}",
            ], stdout=subprocess.DEVNULL, check=True)
            row[name] = median(retained_ms(raw, repetitions=4, iterations=10, discard=1))
        report["orders"].append(order)
        report["rounds_ms"].append(row)
        (out / "results.json").write_text(json.dumps(report, indent=2))
        print(i, {k: round(v, 2) for k, v in row.items()}, flush=True)

    rounds = report["rounds_ms"]
    report["summary"] = {}
    for name in names:
        savings = [100 * (1 - row[name] / row["control"]) for row in rounds]
        report["summary"][name] = {
            "median_ms": median(row[name] for row in rounds),
            "median_paired_saving_pct": median(savings),
            "faster_rounds": sum(value > 0 for value in savings),
        }
    (out / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
