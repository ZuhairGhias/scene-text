"""Collect separate GPU event traces for the selected kernel after whole-model timing."""
import json
from pathlib import Path
import statistics
import subprocess

BENCHMARK = "pixel-targets/runtime-flush/iree-benchmark-module"
BENCHMARK_SHA256 = "14c8572693dd1a1d447205782bf6764057f3b1c830956588464e48c430ef10b7"
EXPORTER = "/home/zuhair/workspaces/cs521-scene-text/.venv/bin/iree-profile"
TARGET = "dbnet_dispatch_83_transpose_256x3840_f32"
TRACE_SPECS = {
    "transpose": (TARGET, {"fp32":[3840, 1, 1], "candidate":[3840, 1, 1]}),
    "dot": ("dbnet_dispatch_92_matmul_61440x1x256_f32",
            {"fp32":[240, 1, 1], "candidate":[7680, 1, 1]}),
}
ORDER = ("fp32", "candidate", "candidate", "fp32")


def parse_capture(records, experiment="transpose", role="fp32"):
    target, grids = TRACE_SPECS[experiment]
    expected_grid = grids[role]
    groups = []
    for line in records:
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("record_type") != "dispatch_event":
            continue
        key = event.get("key", "")
        if key.startswith("dbnet_dispatch_0_"):
            groups.append([])
        if groups and key.startswith("dbnet_"):
            groups[-1].append(event)
    if len(groups) != 5 or any(len(group) != 94 for group in groups):
        raise ValueError("Expected five full 94-launch DBNet invocations in the trace")
    samples = []
    for group in groups:
        events = [event for event in group if event["key"] == target]
        if len(events) != 1:
            raise ValueError(f"Expected {target} exactly once per invocation")
        event = events[0]
        duration = event.get("duration_ns")
        if (not event.get("valid") or not event.get("derived_time_available")
                or type(duration) is not int or duration <= 0
                or event.get("workgroup_count") != expected_grid or event.get("workgroup_size") != [64, 1, 1]):
            raise ValueError(f"Invalid duration or unexpected dispatch dimensions for {role} {target}")
        samples.append(duration / 1e6)
    return {"durations_ms":samples, "retained_ms":samples[2:],
            "workgroup_count":events[0]["workgroup_count"], "workgroup_size":events[0]["workgroup_size"]}


def export_trace(trace, experiment="transpose", role="fp32"):
    trace = Path(trace).resolve()
    if len(trace.drive) != 2 or trace.drive[1] != ":":
        raise ValueError("Expected a local Windows drive path for the GPU trace")
    linux_path = "/mnt/" + trace.drive[0].lower() + "/" + "/".join(trace.parts[1:])
    export = trace.with_suffix(".jsonl")
    with export.open("w",encoding="utf-8") as out:
        completed = subprocess.run(["wsl","-d","Ubuntu-24.04","--",EXPORTER,"export",
                                    "--format=ireeperf-jsonl",linux_path],
                                   stdout=out,stderr=subprocess.PIPE,text=True,errors="replace",timeout=180)
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or "GPU trace exporter failed")
    with export.open(encoding="utf-8") as src:
        return parse_capture(src, experiment, role)


def capture_pair(shell, stage, pull, remote, files, modules_by_role, gpu_uri, shape, feed, out, experiment="transpose"):
    benchmark = stage("trace-benchmark", BENCHMARK, True)
    trace_dir = out / f"{experiment}-traces"
    trace_dir.mkdir()
    captures = []
    for index, role in enumerate(ORDER, 1):
        filename = f"{experiment}-{index}-{role}.ireeprof"
        files.add(filename)
        phone_path = remote + "/" + filename
        shell([remote+"/"+benchmark, "--device="+gpu_uri, "--module="+remote+"/"+modules_by_role[role],
               "--function=dbnet", "--input="+shape+"=@"+remote+"/"+feed, "--batch_size=1",
               "--batch_concurrency=1", "--benchmark_min_time=1x", "--benchmark_repetitions=5",
               "--device_profiling_mode=dispatch-events,queue-events,executable-metadata",
               "--device_profiling_output="+phone_path], 300)
        pull(phone_path, trace_dir/filename)
        captures.append({"role":role, "file":filename})
    # Save all raw profiles before running the host decoder, so a later export can be retried.
    samples = {"fp32":[], "candidate":[]}
    for capture in captures:
        capture.update(export_trace(trace_dir/capture["file"], experiment, capture["role"]))
        samples[capture["role"]].extend(capture["retained_ms"])
    times = {key:statistics.median(v) for key,v in samples.items()}
    return {"event":TRACE_SPECS[experiment][0], "scope":f"GPU event time for this {experiment} only, instrumented separately",
            "protocol":"ABBA profiles, five invocations each, last three retained per profile",
            "trace_dir":trace_dir.name, "captures":captures, "fp32_ms":times["fp32"],
            "candidate_ms":times["candidate"], "ms_saved":times["fp32"]-times["candidate"]}

