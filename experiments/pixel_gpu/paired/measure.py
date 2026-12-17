"""Compare two DBNet builds on the Pixel with both models resident."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired.blocks import block_means, summarize
from repeat import runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "input", "runner", "run-module", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--device", default="vulkan")
    parser.add_argument("--blocks", type=int, nargs="+", default=[12, 24],
                        help="Block counts in control-first and optionally candidate-first order")
    parser.add_argument("--no-wake-lock", action="store_true")
    args = parser.parse_args()
    if len(args.blocks) > 2 or any(n not in range(2, 101, 2) for n in args.blocks):
        parser.error("Specify one or two even block counts from 2 to 100")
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
        pairs = []
        summary = []
        orders = [("control", "mixed"), ("mixed", "control")]
        for count, (first, second) in zip(args.blocks, orders):
            command = [*adb, "shell", "sh", paths["measure.sh"], remote, "run", args.device,
                       first + ".vmfb", second + ".vmfb", first + ".f32", second + ".f32",
                       "1x3x192x320xf32", "input.f32", str(count)]
            if args.no_wake_lock:
                command.append("no-wake-lock")
            raw = subprocess.check_output(command, text=True)
            (args.out / f"paired-{count}-{first}.log").write_text(raw)
            rows = [json.loads(line) for line in raw.splitlines() if line.startswith("{")]
            samples = [row for row in rows if "elapsed_ns" in row]
            if len(samples) != 4 * count:
                raise ValueError(f"Incomplete paired run for {count} blocks")
            changes = []
            for i in range(count):
                group = samples[4*i:4*i + 4]
                order = "".join(row["arm"] for row in group)
                if order != ("ABBA" if i % 2 == 0 else "BAAB"):
                    raise ValueError(f"Unexpected order in block {i + 1}: {order}")
                times = [row["elapsed_ns"] for row in group]
                control, mixed = block_means(times, i + 1, first == "mixed")
                pairs.append((control, mixed))
                changes.append(100 * (1 - mixed / control))
            summary.append({"blocks": count, "loaded_first": first, "paired_savings_pct": changes,
                            "median_paired_saving_pct": median(changes)})
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        _, _, change, wins = summarize(pairs)
        print(f"Median paired latency change {change:+.2f}% (candidate faster in {wins}/{len(pairs)} blocks)")


if __name__ == "__main__":
    main()
