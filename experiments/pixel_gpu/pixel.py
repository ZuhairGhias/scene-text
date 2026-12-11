"""Capture DBNet or CRAFT inference on an ADB-connected Pixel."""
import argparse
from pathlib import Path
from statistics import median
import json
import subprocess
from uuid import uuid4

FIXTURES = Path(__file__).resolve().parents[2] / "android_benchmark_apk/assets/fixtures"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["profile", "benchmark"])
    parser.add_argument("model", type=Path)
    parser.add_argument("--runner", type=Path, required=True, help="Android arm64 iree-benchmark-module")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this capture")
    parser.add_argument("--serial", help="ADB serial if more than one device is connected")
    parser.add_argument("--craft", choices=("baseline", "mixed"),
                        help="Use input.f32 and the named CRAFT reference beside the model")
    args = parser.parse_args()
    fixtures = args.model.parent if args.craft else FIXTURES
    reference = fixtures / (args.craft + "-reference.f32" if args.craft else "reference.f32")
    shape, function = ("1x3x96x160xf32", "main") if args.craft else ("1x3x192x320xf32", "dbnet")
    adb = ["adb"] + (["-s", args.serial] if args.serial else [])
    def device(*command):
        subprocess.run([*adb, *map(str, command)], check=True)

    args.out.mkdir(parents=True, exist_ok=False)
    remote = "/data/local/tmp/dbnet-" + uuid4().hex
    device("shell", "mkdir", remote)
    try:
        device("push", args.runner, remote + "/bench")
        device("push", args.model, remote + "/model.vmfb")
        device("push", fixtures / "input.f32", remote + "/input.f32")
        device("shell", "chmod", "700", remote + "/bench")
        flags = ["--device=vulkan", "--module=model.vmfb", f"--function={function}",
                 f"--input={shape}=@input.f32", "--batch_size=1",
                 "--batch_concurrency=1", "--benchmark_repetitions=5",
                 "--enable_output_processing=true", "--output=@output.f32",
                 "--benchmark_out_format=json", "--benchmark_out=timing.json"]
        if args.mode == "profile":
            flags += ["--benchmark_min_time=1x",
                      "--device_profiling_mode=dispatch-events,queue-events,executable-metadata",
                      "--device_profiling_output=dispatches.ireeprof"]
        else:
            flags.append("--benchmark_min_time=5x")
        device("shell", "cd", remote, "&&", "./bench", *flags)
        for name in ["timing.json", "output.f32"] + (["dispatches.ireeprof"] if args.mode == "profile" else []):
            device("pull", remote + "/" + name, args.out / name)
    finally:
        device("shell", "rm", "-rf", remote)

    import struct
    def probabilities(path):
        return struct.unpack("<7680f" if args.craft else "<61440f", path.read_bytes())
    actual = probabilities(args.out / "output.f32")
    expected = probabilities(reference)
    tol = 2e-3 if args.craft == "mixed" else 1e-4
    if not all(abs(a-b) <= tol + tol*abs(b) and (args.craft or (a > .3) == (b > .3))
               for a, b in zip(actual, expected)):
        raise ValueError("Output differs from the reference fixture")
    if args.mode == "benchmark":
        rows = json.loads((args.out / "timing.json").read_text())["benchmarks"]
        scale = {"s": 1000, "ms": 1, "us": .001, "ns": .000001}
        times = [row["real_time"] * scale[row["time_unit"]] for row in rows if row["run_type"] == "iteration"]
        print(f"Median of final three repeats: {median(times[2:]):.2f} ms")
    print("Fixture passed.", args.out)


if __name__ == "__main__":
    main()
