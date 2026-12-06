"""Measure CS 521 selective-precision artifacts with the previously verified Pixel runner."""
import argparse
import json
import math
import re
import runpy
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[2]
BASE = runpy.run_path(str(KIT / "run-pixel.py"), run_name="cs521_existing_helpers")
ROOT = KIT / "pixel-fp16"
RUNNERS = KIT / "pixel-targets" / "runtime-flush"
FIXED = KIT / "pixel-baselines" / "stock-im2col.vmfb"
STOCK_SHA = "79283c24b4e81b6306db99f05301a09522b63042edb7e64f25ddc796153d9c8e"
run, sha, save = (BASE[k] for k in ("run", "sha256", "save"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("session", type=Path)
sub = parser.add_subparsers(dest="action", required=True)
sub.add_parser("init")
add = sub.add_parser("add")
add.add_argument("name")
add.add_argument("binary", type=Path)
tim = sub.add_parser("time")
tim.add_argument("tag")
tim.add_argument("rounds", type=int)
tim.add_argument("names", nargs="+")
sub.add_parser("cleanup")
args = parser.parse_args()
out = args.session
meta = out / "session.json"

if args.action == "init":
    out.mkdir(parents=True, exist_ok=False)
    listing = run(["adb", "devices", "-l"])
    devices = [line.split()[0] for line in listing.splitlines() if "model:Pixel_10_Pro" in line.split() and line.split()[1] == "device"]
    if len(devices) != 1:
        raise RuntimeError("Expected one physical Pixel 10 Pro")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    state = {"remote": "/data/local/tmp/cs521-dbnet-f16-" + stamp, "serial": devices[0], "files": [], "models": {}}
else:
    state = json.loads(meta.read_text())
remote = state["remote"]
if not re.fullmatch(r"/data/local/tmp/cs521-dbnet-f16-\d{8}T\d+Z", remote):
    raise ValueError(remote)
adb = ["adb", "-s", state["serial"]]
def shell(*command):
    return run([*adb, "shell", *command], timeout=180)
def localname(name):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name):
        raise ValueError(name)
    return remote + "/" + name
def register(name):
    path = localname(name)
    if name not in state["files"]:
        state["files"].append(name)
        save(meta, state)
    return path
def push(path, name):
    if state.get("staged_sha", {}).get(name) == sha(path):
        return
    run([*adb, "push", str(path), register(name)])
def collect(path, name):
    run([*adb, "pull", path, str(out / name)])
def thermal(name):
    (out / name).write_text(shell("dumpsys", "thermalservice"), encoding="utf-8")
def check(name, binary):
    if name in state["models"]:
        raise ValueError("Model already registered " + name)
    module_name = name + ".vmfb"
    push(binary, module_name)
    model = {"sha256": sha(binary), "host_module": str(binary.resolve())}
    state["models"][name] = model
    save(meta, state)
    file = name + ".f32"
    result = register(file)
    try:
        shell(localname("iree-run-module"), *flags(name), "--output=@" + result)
        collect(result, file)
        data = np.fromfile(out / file, dtype="<f4")
        ref = np.fromfile(out / "stock.f32" if name != "stock" else KIT / "reference.f32", dtype="<f4")
        if data.shape != (61440,) or data.shape != ref.shape or not np.isfinite(data).all():
            raise ValueError("Nonfinite output or wrong shape")
        delta = np.abs(data - ref)
        model["fixture"] = {"reference": "Pixel stock-im2col" if name != "stock" else "frozen FP32 reference",
                            "sha256": sha(out / file), "max_abs": float(delta.max()),
                            "mean_abs": float(delta.mean()), "p99_abs": float(np.percentile(delta, 99)),
                            "reference_threshold_mask_flips": int(np.count_nonzero((data > np.float32(.30)) != (ref > np.float32(.30)))),
                            "outside_fp32_tolerance": int(np.count_nonzero(delta > .0001 + .0001 * np.abs(ref))),
                            "min": float(data.min()), "max": float(data.max())}
        if name == "stock" and (model["fixture"]["reference_threshold_mask_flips"] or model["fixture"]["outside_fp32_tolerance"]):
            raise ValueError("Stock does not reproduce fixture")
    except Exception as exc:
        model["error"] = str(exc)
        save(meta, state)
        raise
    save(meta, state)
    print(name, model["fixture"], flush=True)
def flags(name):
    return ["--device=" + state["gpu"]["uri"], "--module=" + localname(name + ".vmfb"), "--function=dbnet", "--input=1x3x192x320xf32=@" + localname("input.f32")]

if args.action == "init":
    if shell("getprop", "ro.product.model").strip() != "Pixel 10 Pro" or shell("getprop", "ro.kernel.qemu").strip() == "1":
        raise RuntimeError("Wrong device")
    runtime = json.loads((RUNNERS / "build.json").read_text())
    if sha(FIXED) != STOCK_SHA or any(sha(KIT / k) != v for k,v in BASE["FIXTURE_HASHES"].items()):
        raise ValueError("Fixture or baseline checksum")
    if any(sha(RUNNERS / k) != v for k,v in runtime["binaries"].items()):
        raise ValueError("Runner checksum")
    shell("mkdir", remote)
    state["runners"] = runtime["binaries"]
    state["runtime_revision"] = runtime["source_revision"]
    state["reference_sha256"] = BASE["FIXTURE_HASHES"]
    state["build"] = shell("getprop", "ro.build.fingerprint").strip()
    save(meta, state)
    for name in runtime["binaries"]:
        push(RUNNERS / name, name)
        shell("chmod", "755", localname(name))
    push(KIT / "input.f32", "input.f32")
    details = shell(localname("iree-run-module"), "--dump_devices=vulkan")
    (out / "vulkan-device.txt").write_text(details, encoding="utf-8")
    state["gpu"] = BASE["hardware_device"](details)
    save(meta, state)
    thermal("thermal-initial.txt")
    check("stock", FIXED)
elif args.action == "add":
    check(args.name, args.binary)
elif args.action == "time":
    tag, names, count = args.tag, args.names, len(args.names)
    if len(set(names)) != count or "stock" not in names or any(not state["models"][n].get("fixture") for n in names):
        raise ValueError("Expected verified fixtures and stock")
    scheduled = [0] + [i//2 + 1 if i % 2 == 0 else count - (i+1)//2 for i in range(count-1)]
    result_file = out / (tag + ".json")
    if result_file.exists():
        raise FileExistsError(result_file)
    results = {"protocol": "New process per model/round, 12 separate synchronous batch-1 invocations, first two excluded, real time, ms. Cyclically rotated order.", "models": {n:state["models"][n]["sha256"] for n in names}, "rounds": []}
    thermal(tag + "-thermal-before.txt")
    for index in range(args.rounds):
        sequence = scheduled[::-1] if count % 2 and index//count % 2 else scheduled
        order = [names[(i+index)%count] for i in sequence]
        row = {"order": order, "samples_ms": {}, "medians_ms": {}}
        results["rounds"].append(row)
        for name in order:
            filename = f"{tag}-{index+1:02d}-{name}.json"
            result = register(filename)
            shell(localname("iree-benchmark-module"), *flags(name), "--batch_size=1", "--batch_concurrency=1", "--benchmark_min_time=1x", "--benchmark_repetitions=12", "--benchmark_out_format=json", "--benchmark_out=" + result)
            collect(result, filename)
            raw = json.loads((out / filename).read_text())["benchmarks"]
            factors = {"s": 1000, "ms": 1, "us": .001, "ns": .000001}
            samples = [x["real_time"]*factors[x["time_unit"]] for x in raw if x.get("run_type") == "iteration"]
            if len(samples) != 12 or not all(math.isfinite(x) and x>0 for x in samples):
                raise ValueError("Invalid real-time samples")
            row["samples_ms"][name] = samples
            row["medians_ms"][name] = statistics.median(samples[2:])
            print(tag, index+1, name, round(row["medians_ms"][name], 2), flush=True)
            save(result_file, results)
    results["medians_ms"] = {name:statistics.median(row["medians_ms"][name] for row in results["rounds"]) for name in names}
    results["paired_wins_against_stock"] = {name:sum(row["medians_ms"][name] < row["medians_ms"]["stock"] for row in results["rounds"]) for name in names if name != "stock"}
    thermal(tag + "-thermal-after.txt")
    save(result_file, results)
    print(results["medians_ms"], flush=True)
elif args.action == "cleanup":
    if state.get("cleaned"):
        raise ValueError("Already cleaned")
    for i in range(0, len(state["files"]), 30):
        shell("rm", "-f", *[localname(name) for name in state["files"][i:i+30]])
    shell("rmdir", remote)
    state["cleaned"] = True
    save(meta, state)
