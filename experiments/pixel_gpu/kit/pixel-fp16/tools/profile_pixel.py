"""Profile already registered CS 521 variants separately from uninstrumented latency runs."""
import argparse, collections, json, re, statistics, subprocess
from pathlib import Path

arg = argparse.ArgumentParser()
arg.add_argument("session", type=Path)
arg.add_argument("names", nargs="+")
a = arg.parse_args()
statefile = a.session / "session.json"
state = json.loads(statefile.read_text())
out = a.session / "traces"
out.mkdir(exist_ok=True)
adb = ["adb", "-s", state["serial"]]
remote = state["remote"]
assert re.fullmatch(r"/data/local/tmp/cs521-dbnet-f16-\d{8}T\d+Z", remote)
def run(args):
    r = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=300)
    if r.returncode: raise RuntimeError(r.stdout + r.stderr)
    return r.stdout
def add(name):
    if name not in state["files"]:
        state["files"].append(name)
        statefile.write_text(json.dumps(state,indent=2))
    return remote+"/"+name
for name in a.names:
    assert re.fullmatch(r"[a-zA-Z0-9_-]+",name) and state["models"][name].get("fixture")
    prof = add(name+".ireeprof")
    trace = out / (name+".ireeprof")
    if trace.exists(): raise FileExistsError(trace)
    command = [*adb,"shell",remote+"/iree-benchmark-module","--device="+state["gpu"]["uri"],"--module="+remote+"/"+name+".vmfb","--function=dbnet","--input=1x3x192x320xf32=@"+remote+"/input.f32","--batch_size=1","--batch_concurrency=1","--benchmark_min_time=1x","--benchmark_repetitions=5","--device_profiling_mode=dispatch-events,queue-events,executable-metadata","--device_profiling_output="+prof]
    run(command)
    run([*adb,"pull",prof,str(trace)])
    wp="/mnt/c/"+trace.resolve().as_posix()[3:]
    exp = ["wsl","-d","Ubuntu-24.04","--","/home/zuhair/workspaces/cs521-scene-text/.venv/bin/iree-profile","export","--format=ireeperf-jsonl",wp]
    exported=run(exp)
    (out/(name+".jsonl")).write_text(exported,encoding="utf-8")
    groups=[]
    for l in exported.splitlines():
        r=json.loads(l)
        if r.get("record_type") != "dispatch_event": continue
        if r["key"].startswith("dbnet_dispatch_0_"):
            groups.append([])
        if groups and r["key"].startswith("dbnet_"):
            if not r["valid"] or not r.get("derived_time_available"): raise ValueError(r)
            groups[-1].append(r)
    if len(groups)!=5 or len({len(g) for g in groups})!=1: raise ValueError([len(g) for g in groups])
    values=[]
    for group in groups[2:]:
        selected={}
        for r in group:
            match=re.search(r"dispatch_(\d+)_",r["key"])
            if match and int(match[1]) in (68,86,89) and "matmul" in r["key"]:
                selected[match[1]]={"key":r["key"], "time_ms":r["duration_ns"]/1e6,"workgroup":r["workgroup_size"],"groups":r["workgroup_count"]}
        values.append(selected)
    common=set(values[0]).intersection(*[set(x) for x in values])
    med={site:statistics.median(x[site]["time_ms"] for x in values) for site in sorted(common)}
    info={"variant":name, "module_sha":state["models"][name]["sha256"], "command":command[2:],"capture":"5 separately instrumented invocations, report last 3", "launch_counts":[len(g) for g in groups],"samples":values,"median_target_ms":med}
    (out/(name+".json")).write_text(json.dumps(info,indent=2))
    print(name,med,flush=True)
