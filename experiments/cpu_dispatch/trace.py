"""Capture one whole-detector CPU trace and rank dispatch wall times."""
import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", required=True, type=Path, help="directory of IREE 3.13 tools")
    p.add_argument("--modules", required=True, type=Path)
    p.add_argument("--fixture", required=True, type=Path)
    p.add_argument("--models", required=True, nargs="+")
    p.add_argument("--cpus", default="0,2")
    args = p.parse_args()
    os.sched_setaffinity(0, set(map(int, args.cpus.split(","))))
    for name in args.models:
        base = args.modules / name
        trace = base.with_suffix(".ireeprof")
        subprocess.run([str(args.bin / "iree-run-module"), "--device=local-task",
                        f"--task_topology_cpu_ids={args.cpus}", f"--module={base.with_suffix('.vmfb')}",
                        "--function=dbnet", f"--input=1x3x192x320xf32=@{args.fixture / 'input.f32'}",
                        f"--output=@{base.with_suffix('.npy')}", "--device_profiling_mode=host-execution,queue-events,executable-metadata",
                        f"--device_profiling_output={trace}"], check=True)
        data = subprocess.check_output([str(args.bin / "iree-profile"), "export",
                                       "--format=ireeperf-jsonl", str(trace)], text=True)
        (args.modules / f"{name}-events.jsonl").write_text(data)
        events = [json.loads(line) for line in data.splitlines()]
        host = [e for e in events if e.get("record_type") == "host_execution_event" and e["valid"]]
        dispatches = sorted(({"name": e["key"], "wall_ms": e["duration_ns"] / 1e6}
                             for e in host if e["op"] == "dispatch"), key=lambda d: -d["wall_ms"])
        if not dispatches:
            raise ValueError("No CPU dispatch spans in trace")
        (args.modules / f"{name}-dispatches.json").write_text(json.dumps(dispatches, indent=2) + "\n")
        print(name, dispatches[:3])


if __name__ == "__main__":
    main()
