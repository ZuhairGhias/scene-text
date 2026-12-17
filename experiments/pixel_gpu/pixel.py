"""Capture DBNet or CRAFT inference on an ADB-connected Pixel."""
import argparse
from pathlib import Path
from statistics import median
import struct
import subprocess

from repeat import retained_ms, runner

FIXTURES = Path(__file__).resolve().parents[2] / "android_benchmark_apk/assets/fixtures"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["profile", "benchmark"])
    parser.add_argument("model", type=Path)
    parser.add_argument("--runner", type=Path, required=True, help="Android arm64 iree-benchmark-module")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this capture")
    parser.add_argument("--serial", default="", help="ADB serial if more than one device is connected")
    parser.add_argument("--craft", choices=("baseline", "mixed"),
                        help="Use input.f32 and the named CRAFT reference beside the model")
    args = parser.parse_args()
    fixtures = args.model.parent if args.craft else FIXTURES
    reference = fixtures / (args.craft + "-reference.f32" if args.craft else "reference.f32")
    shape, function = ("1x3x96x160xf32", "main") if args.craft else ("1x3x192x320xf32", "dbnet")
    args.out.mkdir(parents=True, exist_ok=False)
    files = {"model.vmfb": args.model, "input.f32": fixtures / "input.f32"}
    with runner(args.runner, args.serial, files) as (binary, _, adb):
        remote = binary.rsplit("/", 1)[0]
        flags = [
            "--device=vulkan", "--module=model.vmfb", f"--function={function}",
            f"--input={shape}=@input.f32", "--batch_size=1", "--batch_concurrency=1",
            "--benchmark_repetitions=5", "--enable_output_processing=true",
            "--output=@output.f32", "--benchmark_out_format=json", "--benchmark_out=timing.json",
        ]
        outputs = ["timing.json", "output.f32"]
        if args.mode == "profile":
            flags += [
                "--benchmark_min_time=1x",
                "--device_profiling_mode=dispatch-events,queue-events,executable-metadata",
                "--device_profiling_output=dispatches.ireeprof",
            ]
            outputs.append("dispatches.ireeprof")
        else:
            flags.append("--benchmark_min_time=5x")
        subprocess.run([*adb, "shell", "cd", remote, "&&", "./run", *flags], check=True)
        for name in outputs:
            subprocess.run([*adb, "pull", remote + "/" + name, args.out / name], check=True)

    def probabilities(path):
        return struct.unpack("<7680f" if args.craft else "<61440f", path.read_bytes())
    actual = probabilities(args.out / "output.f32")
    expected = probabilities(reference)
    tol = 2e-3 if args.craft == "mixed" else 1e-4
    if not all(abs(a-b) <= tol + tol*abs(b) and (args.craft or (a > .3) == (b > .3))
               for a, b in zip(actual, expected)):
        raise ValueError("Output differs from the reference fixture")
    if args.mode == "benchmark":
        times = retained_ms(args.out / "timing.json")
        print(f"Median of final three repeats: {median(times):.2f} ms")
    print("Fixture passed.", args.out)


if __name__ == "__main__":
    main()
