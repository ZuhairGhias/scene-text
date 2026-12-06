"""Measure complete, synchronous DBNet invocations in paired, counterbalanced rounds."""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path

import iree.runtime as rt
import numpy as np


def measure(args):
    cores = {int(cpu) for cpu in args.cpus.split(",")}
    os.sched_setaffinity(0, cores)
    rt.flags.parse_flags(f"--task_topology_cpu_ids={args.cpus}")
    config = rt.Config("local-task")
    inputs = np.fromfile(args.fixture / "input.f32", np.float32).reshape(1, 3, 192, 320)
    reference = np.fromfile(args.fixture / "reference.f32", np.float32).reshape(1, 192, 320)
    detector_input = rt.asdevicearray(config.device, inputs)
    runs, fixtures, hashes = {}, {}, {}
    for name in args.models:
        path = args.modules / f"{name}.vmfb"
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        module = rt.VmModule.mmap(config.vm_instance, str(path))
        context = rt.SystemContext(config=config, vm_modules=[module])
        runs[name] = context.modules[module.name]["dbnet"]
        output = runs[name](detector_input).to_host()
        if output.shape != reference.shape or not np.isfinite(output).all():
            raise ValueError(f"{name} returned an invalid map")
        err = float(np.abs(output - reference).max())
        if err > args.max_error:
            raise ValueError(f"{name}: max fixture error {err} exceeds {args.max_error}")
        fixtures[name] = err
    for _ in range(args.warmups):
        for run in runs.values():
            run(detector_input).to_host()
    rng = random.Random(args.seed)
    rows = []
    for start in range(0, args.rounds, len(runs)):
        # Each implementation appears at each position once per complete group.
        names = list(runs)
        rng.shuffle(names)
        rotations = list(range(len(names)))
        rng.shuffle(rotations)
        for rotation in rotations[:args.rounds - start]:
            row = {}
            for name in names[rotation:] + names[:rotation]:
                begin = time.perf_counter_ns()
                runs[name](detector_input).to_host()
                row[name] = (time.perf_counter_ns() - begin) / 1e6
            rows.append(row)
    stats = {}
    boot_rng = np.random.default_rng(args.seed)
    ix = boot_rng.integers(0, len(rows), size=(10000, len(rows)))
    for name in runs:
        samples = np.array([row[name] for row in rows])
        ratios = np.array([row["stock"] / row[name] for row in rows])
        stats[name] = {
            "median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95)),
            "paired_median_speedup": float(np.median(ratios)),
            "paired_bootstrap_95pct": np.percentile(np.median(ratios[ix], axis=1), [2.5, 97.5]).tolist(),
            "rounds_faster_than_stock": int((ratios > 1).sum()),
        }
    data = {
        "command": sys.argv, "kernel": platform.release(), "iree_runtime": version("iree-base-runtime"),
        "logical_cpus": sorted(cores), "worker_count": len(cores), "seed": args.seed,
        "warmups_per_variant": args.warmups, "module_sha256": hashes, "fixture_max_abs": fixtures,
        "scope": "DBNet call on preloaded fixture through host-accessible output, wall clock",
        "raw_rounds_ms": rows, "summary": stats,
    }
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modules", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--cpus", default="0,2")
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--seed", type=int, default=521)
    p.add_argument("--max-error", type=float, default=1e-4)
    args = p.parse_args()
    if "stock" not in args.models or len(set(args.models)) != len(args.models) or args.rounds < 1:
        p.error("include stock exactly once, distinct model names, and at least one round")
    measure(args)
