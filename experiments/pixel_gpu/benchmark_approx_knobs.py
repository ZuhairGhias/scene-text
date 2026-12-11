"""Benchmark the four compiled Vulkan variants at batch one using the same fixture."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess

import numpy as np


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
    if args.device not in info:
        raise ValueError("Requested GPU missing")
    (out/"device.txt").write_text(info)
    names = ["control", "neck", "head", "both"]
    if args.include_half:
        names.append("both-half")
    flags = {}
    report = {"device": args.device, "input_sha256": digest(fixture), "function": "dbnet",
              "shape": [1, 3, 192, 320], "protocol": "Two counterbalanced cycles, one fresh process per model/round, four 10-invocation means, discard first, take median of remaining three. GPU completion included, no postprocessing.",
              "quality_fixture": {}, "orders": [], "rounds_ms": []}
    for name in names:
        model = args.models / (name + ".vmfb")
        if digest(model) != json.loads((args.models/(name+"-build.json")).read_text())["module_sha256"]:
            raise ValueError("Model hash mismatch: " + name)
        flags[name] = ["--device="+args.device, "--module="+str(model), "--function=dbnet", "--input=1x3x192x320xf32=@"+str(fixture)]
        output = out / (name+".f32")
        subprocess.run([run_module, *flags[name], "--output=@"+str(output)], check=True)
        data = np.fromfile(output, dtype="<f4")
        if data.shape != (61440,) or not np.isfinite(data).all() or data.min() < 0 or data.max() > 1:
            raise ValueError("Invalid probability map: "+name)
        if name == "control":
            if not np.allclose(data, oracle, atol=1e-4, rtol=1e-4):
                raise ValueError("FP32 GPU control differs from PyTorch")
            ref = data
        report["quality_fixture"][name] = {"module_sha256": digest(model), "max_abs_vs_control": float(abs(data-ref).max()), "mask_flips": int(np.count_nonzero((data>.30)!=(ref>.30)))}
    base_order = [0, 1, 3, 2]
    if args.include_half:
        base_order = [0, 1, 4, 2, 3]
    first_cycle = list(range(0, len(names), 2)) + list(range(1, len(names), 2))
    shifts = first_cycle + first_cycle[::-1]
    for i, shift in enumerate(shifts):
        order = [names[(k+shift)%len(names)] for k in (base_order if i < len(names) else base_order[::-1])]
        row = {}
        for name in order:
            raw = out / f"round-{i+1:02d}-{name}.json"
            subprocess.run([benchmark, *flags[name], "--batch_size=1", "--batch_concurrency=1", "--benchmark_min_time=10x", "--benchmark_repetitions=4", "--benchmark_out_format=json", "--benchmark_out="+str(raw)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
            data = [r for r in json.loads(raw.read_text())["benchmarks"] if r.get("run_type") == "iteration"]
            if len(data) != 4 or any(r["iterations"] != 10 for r in data):
                raise ValueError(f"Unexpected timing records: {raw}")
            factors = {"s":1000, "ms":1, "us":.001, "ns":1e-6}
            samples = [r["real_time"]*factors[r["time_unit"]] for r in data[1:]]
            if not all(math.isfinite(t) and t>0 for t in samples):
                raise ValueError(f"Invalid timing: {raw}")
            row[name] = median(samples)
        report["orders"].append(order)
        report["rounds_ms"].append(row)
        (out/"results.json").write_text(json.dumps(report, indent=2))
        print(i+1, {k:round(v,2) for k,v in row.items()}, flush=True)
    report["summary"] = {name: {"median_ms": median(r[name] for r in report["rounds_ms"]),
        "median_paired_saving_pct": median(100*(1-r[name]/r["control"]) for r in report["rounds_ms"]),
        "faster_rounds": sum(r[name]<r["control"] for r in report["rounds_ms"])} for name in names}
    (out/"results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
