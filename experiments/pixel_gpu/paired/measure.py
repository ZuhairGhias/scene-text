"""Repeat the original DBNet Pixel precision comparisons with both models resident."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repeat import runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "input", "runner", "run-module", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--device", default="vulkan")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    files = {"control.vmfb": args.baseline, "mixed.vmfb": args.candidate, "input.f32": args.input,
             "standalone": args.run_module, "measure.sh": Path(__file__).with_suffix(".sh")}
    with runner(args.runner, args.serial, files) as (binary, paths, adb):
        remote = binary.rsplit("/", 1)[0]
        subprocess.run([*adb, "shell", "chmod", "700", paths["standalone"]], check=True)
        for arm in ("control", "mixed"):
            subprocess.run([*adb, "shell", paths["standalone"], "--device=" + args.device,
                            "--module=" + paths[arm + ".vmfb"], "--function=dbnet",
                            "--input=1x3x192x320xf32=@" + paths["input.f32"],
                            "--output=@" + remote + "/" + arm + ".f32"], check=True)
        summary = []
        for count, first, second in [(12, "control", "mixed"), (24, "mixed", "control")]:
            command = [*adb, "shell", "sh", paths["measure.sh"], remote, "run", args.device,
                       first + ".vmfb", second + ".vmfb", first + ".f32", second + ".f32",
                       "1x3x192x320xf32", "input.f32", str(count)]
            raw = subprocess.check_output(command, text=True)
            (args.out / f"paired-{count}.log").write_text(raw)
            rows = [json.loads(line) for line in raw.splitlines() if line.startswith("{")]
            samples = [row for row in rows if "elapsed_ns" in row]
            if len(samples) != 4 * count:
                raise ValueError(f"Incomplete paired run for {count} blocks")
            changes = []
            for block in range(1, count + 1):
                a, b = [mean(r["elapsed_ns"] for r in samples if r["block"] == block and r["arm"] == arm)
                        for arm in ("A", "B")]
                control, mixed = (a, b) if first == "control" else (b, a)
                changes.append(100 * (1 - mixed / control))
            summary.append({"blocks": count, "loaded_first": first, "paired_savings_pct": changes,
                            "median_paired_saving_pct": median(changes)})
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
