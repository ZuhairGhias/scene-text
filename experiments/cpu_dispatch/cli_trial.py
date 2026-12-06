"""Confirm timing in the native IREE runner with a fresh process per sample."""
import argparse
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", required=True, type=Path)
    p.add_argument("--modules", required=True, type=Path)
    p.add_argument("--fixture", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--rounds", default=6, type=int)
    p.add_argument("--cpus", default="0,2")
    p.add_argument("--seed", default=1521, type=int)
    args = p.parse_args()
    os.sched_setaffinity(0, set(map(int, args.cpus.split(","))))
    rng = random.Random(args.seed)
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        bench = Path(temp) / "sample.json"
        for r in range(args.rounds):
            names = args.models.copy()
            rng.shuffle(names)
            row = {}
            for name in names:
                flags = [str(args.bin), "--device=local-task", f"--task_topology_cpu_ids={args.cpus}",
                         f"--module={args.modules / (name + '.vmfb')}", "--function=dbnet",
                         f"--input=1x3x192x320xf32=@{args.fixture / 'input.f32'}",
                         "--benchmark_min_time=2x", "--benchmark_repetitions=4",
                         "--benchmark_out_format=json", f"--benchmark_out={bench}"]
                subprocess.run(flags, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               text=True, check=True)
                data = json.loads(bench.read_text())
                samples = [b["real_time"] * {"ns": 1e-6, "us": .001, "ms": 1, "s": 1000}[b["time_unit"]]
                           for b in data["benchmarks"] if b.get("run_type") == "iteration"]
                if len(samples) != 4:
                    raise ValueError(f"Expected four repetitions in the native benchmark: {samples}")
                row[name] = samples
            rows.append(row)
    med = lambda runs: float(np.median(runs))
    paired = {name: [med(row[name][1:]) for row in rows] for name in args.models}
    summary = {name: {"median_ms": med(v), "by_process_ms": v,
                      "paired_speedup": med(np.array(paired["stock"]) / v)}
               for name, v in paired.items()}
    args.output.write_text(json.dumps({
        "rounds": args.rounds, "seed": args.seed, "binary": str(args.bin), "cpu_ids": args.cpus,
        "scope": "Native IREE whole invocation; 4 x 2 invocations per process; omit first pair",
        "last_command": flags, "raw_ms": rows, "summary": summary,
    }, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
