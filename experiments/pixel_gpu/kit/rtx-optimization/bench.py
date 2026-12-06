"""Benchmark CS 521 Vulkan variants on the physical RTX using the frozen Pixel fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import runpy
import statistics
import subprocess
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BIN = ROOT / "rtx-vulkan"
RUN = BIN / "iree-run-module.exe"
BENCHMARK = BIN / "iree-benchmark-module.exe"


def invoke(args):
    return subprocess.run(args, check=True, capture_output=True, text=True, errors="replace", timeout=180).stdout


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def orders(names, seed):
    # For even N, each variant occupies each position once and follows each other variant once.
    # For odd N, add the reversed rows to balance predecessor effects.
    n = len(names)
    sequence = [0]
    for i in range(1, n):
        sequence.append((i + 1) // 2 if i % 2 else n - i // 2)
    rows = [[names[(k + shift) % n] for k in sequence] for shift in range(n)]
    if n % 2:
        rows += [row[::-1] for row in rows]
    random.Random(seed).shuffle(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="a new result directory")
    p.add_argument("variants", nargs="+", help="VMFB stems in this directory or its parent")
    args = p.parse_args()
    if len(set(args.variants)) != len(args.variants) or len(args.variants) < 2:
        p.error("Choose at least two distinct models.")
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    inputs = ROOT / "input.f32"
    reference = ROOT / "reference.f32"
    config = runpy.run_path(str(ROOT / "run-pixel.py"))
    for name, known in config["FIXTURE_HASHES"].items():
        assert digest(ROOT / name) == known
    gpu = config["hardware_device"](invoke([RUN, "--dump_devices=vulkan"]))
    assert "RTX 2080 SUPER" in gpu["name"]
    expected = np.fromfile(reference, dtype="<f4").reshape(1, 192, 320)
    evidence = dict(gpu=gpu, input_sha256=digest(inputs), reference_sha256=digest(reference),
                    protocol="fresh process per model per round, preloaded fixture, batch=1; discard first 10-call mean, average two remaining 10-call wall-time means, then take median across rounds",
                    quality={}, orders=[], rounds_ms=[], summary={})
    def save():
        (dest / "results.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    flags = {}
    for name in args.variants:
        candidates = [d / (name + ".vmfb") for d in (HERE, ROOT) if (d / (name + ".vmfb")).is_file()]
        if len(candidates) != 1:
            raise FileNotFoundError(f"Missing or ambiguous module {name}: {candidates}")
        module = candidates[0]
        flags[name] = ["--device=" + gpu["uri"], "--module=" + str(module), "--function=dbnet",
                       "--input=1x3x192x320xf32=@" + str(inputs)]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "map.npy"
            invoke([RUN, *flags[name], "--output=@" + str(output)])
            actual = np.load(output)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape and np.isfinite(actual).all()
        max_abs = float(np.max(np.abs(actual - expected)))
        flips = int(np.count_nonzero((actual > .30) != (expected > .30)))
        passed = bool(np.allclose(actual, expected, rtol=1e-4, atol=1e-4)) and flips == 0
        evidence["quality"][name] = dict(pass_check=passed, max_abs=max_abs, mask_flips=flips,
                                         module_sha256=digest(module))
        print(f"{name} reference pass={passed} max_abs={max_abs:.3g} mask_flips={flips}", flush=True)
        save()
    eligible = [n for n in args.variants if evidence["quality"][n]["pass_check"]]
    if len(eligible) < 2 or args.variants[0] not in eligible:
        raise RuntimeError("Insufficient valid candidates or baseline failed")
    for index, row in enumerate(orders(eligible, 521), 1):
        timings = {}
        for name in row:
            raw = dest / f"round-{index:02}-{name}.json"
            invoke([BENCHMARK, *flags[name], "--batch_size=1", "--batch_concurrency=1",
                    "--benchmark_min_time=10x", "--benchmark_repetitions=3",
                    "--benchmark_out_format=json", "--benchmark_out=" + str(raw)])
            records = [r for r in json.loads(raw.read_text())["benchmarks"] if r.get("run_type") == "iteration"]
            assert len(records) == 3 and all(r["iterations"] == 10 for r in records)
            scale = {"s":1000, "ms":1, "us":.001, "ns":1e-6}
            timings[name] = statistics.mean(r["real_time"] * scale[r["time_unit"]] for r in records[1:])
        evidence["orders"].append(row)
        evidence["rounds_ms"].append(timings)
        save()
        print("round", index, {k:round(v,3) for k,v in timings.items()}, flush=True)
    for name in eligible:
        vals = [r[name] for r in evidence["rounds_ms"]]
        evidence["summary"][name] = dict(median_ms=statistics.median(vals), min_ms=min(vals),max_ms=max(vals))
    save()
    print(json.dumps(evidence["summary"], indent=2))


if __name__ == "__main__":
    main()

