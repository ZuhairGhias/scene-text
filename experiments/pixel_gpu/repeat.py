"""Time two Vulkan modules on a desktop or Pixel and save the raw benchmark records."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from uuid import uuid4

MS = {"s": 1000, "ms": 1, "us": 0.001, "ns": 0.000001}


def retained_ms(path, repetitions=5, iterations=5, discard=2):
    """Use repetition means only. Google Benchmark also includes aggregate rows."""
    rows = json.loads(path.read_text())["benchmarks"]
    runs = [row for row in rows if row["run_type"] == "iteration"]
    if len(runs) != repetitions or any(row["iterations"] != iterations for row in runs):
        raise ValueError(f"Unexpected repetition or iteration count in {path}")
    times = [row["real_time"] * MS[row["time_unit"]] for row in runs[discard:]]
    if not all(math.isfinite(ms) and ms > 0 for ms in times):
        raise ValueError(f"Invalid timing in {path}")
    return times


@contextmanager
def runner(binary, serial, files):
    """None runs locally. An empty serial lets ADB select the only connected device."""
    if serial is None:
        yield str(binary.resolve()), {key: str(path.resolve()) for key, path in files.items()}, None
        return
    adb = ["adb"] + (["-s", serial] if serial else [])
    remote = "/data/local/tmp/scene-text-" + uuid4().hex
    subprocess.run([*adb, "shell", "mkdir", remote], check=True)
    try:
        subprocess.run([*adb, "push", binary, remote + "/run"], check=True)
        subprocess.run([*adb, "shell", "chmod", "700", remote + "/run"], check=True)
        for key, path in files.items():
            subprocess.run([*adb, "push", path, remote + "/" + key], check=True)
        yield remote + "/run", {key: remote + "/" + key for key in files}, adb
    finally:
        subprocess.run([*adb, "shell", "rm", "-r", remote], check=True)


def measure(args):
    import numpy as np

    files = {"baseline.vmfb": args.baseline, "candidate.vmfb": args.candidate, "input.f32": args.input}
    args.out.mkdir(parents=True, exist_ok=False)
    references = [np.fromfile(path, "<f4") for path in (args.baseline_reference, args.candidate_reference)]
    pairs = []
    with runner(args.runner, args.serial, files) as (binary, paths, adb):
        orders = ((0, 1), (1, 0), (1, 0), (0, 1))
        for pair, order in enumerate(orders[:args.pairs]):
            times = {}
            for index in order:
                variant = ("baseline", "candidate")[index]
                stem = f"pair-{pair + 1}-{variant}"
                local = args.out / stem
                dest = paths["input.f32"].rsplit("/", 1)[0] + "/" + stem if adb else str(local.resolve())
                flags = [binary, "--device=" + args.device, "--module=" + paths[variant + ".vmfb"],
                         "--function=" + args.function, "--input=" + args.shape + "=@" + paths["input.f32"],
                         "--batch_size=1", "--batch_concurrency=1", "--benchmark_repetitions=5",
                         "--benchmark_min_time=5x", "--enable_output_processing=true", "--output=@" + dest + ".f32",
                         "--benchmark_out_format=json", "--benchmark_out=" + dest + ".json"]
                subprocess.run([*adb, "shell", *flags] if adb else flags, check=True)
                if adb:
                    for ext in (".json", ".f32"):
                        subprocess.run([*adb, "pull", dest + ext, local.with_suffix(ext)], check=True)
                actual = np.fromfile(local.with_suffix(".f32"), "<f4")
                np.testing.assert_allclose(actual, references[index], rtol=args.tolerance, atol=args.tolerance)
                times[variant] = retained_ms(local.with_suffix(".json"))
            pairs.append(times)
    savings = [100 * (1 - median(p["candidate"]) / median(p["baseline"])) for p in pairs]
    summary = {"pairs_ms": pairs, "paired_savings_percent": savings,
               "median_paired_savings_percent": median(savings),
               "pooled_median_ms": {v: median(t for p in pairs for t in p[v]) for v in pairs[0]}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "baseline", "candidate", "input", "baseline-reference", "candidate-reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--serial", help="ADB serial for Android. Omit for desktop Vulkan.")
    parser.add_argument("--pairs", type=int, choices=(2, 4), default=4)
    parser.add_argument("--device", default="vulkan", help="Exact Vulkan URI when the host has multiple GPUs")
    parser.add_argument("--shape", default="1x3x96x160xf32")
    parser.add_argument("--function", default="main")
    parser.add_argument("--tolerance", type=float, default=0.0001)
    measure(parser.parse_args())
