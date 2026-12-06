"""Run the next CS 521 DBNet comparisons on one physical Pixel 10 Pro."""
import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import re
import runpy
import shlex
import statistics
import subprocess
import sys
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
SMALL = (192, 320)
LARGE = (384, 640)
COMMON = "pixel-next/legal320/stock.vmfb"
REQUIREMENTS = "pixel-next/storage-requirements.json"
STANDALONE = "pixel-targets/runtime-flush/iree-run-module"
PAIR = {SMALL: "pixel-fp16/tools/paired-runner-verified", LARGE: "pixel-next/paired-large"}
DETECT_GPU = runpy.run_path(str(KIT / "run-pixel.py"), run_name="gpu_helpers")["hardware_device"]
# Every row compares against the optimized FP32 build at its own resolution.
CASES = [
    ("head", SMALL, COMMON, "pixel-next/legal320/head.vmfb", "input.f32", "reference.f32", False),
    ("stage4", SMALL, COMMON, "pixel-next/legal320/stage4.vmfb", "input.f32", "reference.f32", False),
    ("size320", SMALL, COMMON, "pixel-next/legal320/packed.vmfb", "pixel-next/large/input-320.f32", "pixel-next/large/reference-320.f32", True),
    ("size640", LARGE, "pixel-next/large/stock-large.vmfb", "pixel-next/large/packed-large.vmfb", "pixel-next/large/input.f32", "pixel-next/large/reference.f32", True),
]

OPT_IN_MODELS = {
    "patch": "pixel-next/implicit/neck.vmfb",
    "transpose": "pixel-next/transpose/neck.vmfb",
    "dot": "pixel-next/reduction/head.vmfb",
}

def manifest_path(candidate):
    return Path(candidate).with_name("manifest.json").as_posix()

def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save(path, data):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)

def probability(path, h, w):
    x = np.fromfile(path, dtype="<f4")
    if x.size != h*w or not np.isfinite(x).all() or x.min() < -1e-6 or x.max() > 1.000001:
        raise ValueError(f"Invalid {w}x{h} probability map: {path}")
    return x

def difference(x,y):
    delta = np.abs(x-y)
    return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
            "outside_fp32_tolerance": int(np.count_nonzero(delta > 1e-4+1e-4*np.abs(y))),
            "mask_flips_at_0.30": int(np.count_nonzero((x>np.float32(.30)) != (y>np.float32(.30))))}

def preflight(cases):
    hashes = json.loads((HERE / "assets.json").read_text(encoding="utf-8"))
    required = {STANDALONE, "pixel-next/measure.sh", REQUIREMENTS}
    for name, (h,w), control, candidate, inp, ref, mixed in cases:
        if name in ("transpose","dot"):
            from transpose_trace import BENCHMARK, BENCHMARK_SHA256
            hashes[BENCHMARK] = BENCHMARK_SHA256
            required.add(BENCHMARK)
        if name in OPT_IN_MODELS:
            manifest = manifest_path(candidate)
            manifest_bytes = (KIT/manifest).read_bytes()
            spec = json.loads(manifest_bytes)
            if spec["control_sha256"] != hashes[control]:
                raise ValueError(f"The {name} experiment requires a different FP32 control")
            hashes[candidate] = spec["candidate_sha256"]
            hashes[manifest] = hashlib.sha256(manifest_bytes).hexdigest()
            required.add(manifest)
        required.update((control, candidate, inp, ref, PAIR[(h,w)]))
        if (KIT/inp).stat().st_size != 3*h*w*4:
            raise ValueError("Unexpected input shape: "+inp)
        probability(KIT/ref,h,w)
        if mixed:
            oracle="pixel-next/large/"+("candidate-reference.f32" if (h,w)==LARGE else "candidate-reference-320.f32")
            required.add(oracle)
            probability(KIT/oracle,h,w)
    for name in sorted(required):
        if checksum(KIT/name) != hashes[name]:
            raise ValueError("Asset checksum mismatch: "+name)
    selected_hashes = {name:hashes[name] for name in sorted(required)}
    specs = model_specs(selected_hashes)
    for _, _, fp32, candidate, *_ in cases:
        for module in (fp32, candidate):
            spec = specs[hashes[module]]
            axes = spec["max_grid_xyz"]
            if len(axes) != 3 or any(n < 1 or n > 65535 for n in axes) or spec["max_storage_buffer_range"] <= 0:
                raise ValueError("Invalid Vulkan requirements for "+module)
    return selected_hashes

def command(argv, timeout=180):
    done = subprocess.run(argv,capture_output=True,text=True,errors="replace",timeout=timeout)
    if done.returncode:
        raise RuntimeError((done.stderr + "\n" + done.stdout).strip() or f"Command exited {done.returncode}")
    return done.stdout

def device(requested):
    rows=[l.split() for l in command(["adb","devices","-l"]).splitlines() if "model:Pixel_10_Pro" in l.split()]
    rows=[r for r in rows if len(r)>1 and r[1]=="device"]
    if requested:
        rows=[r for r in rows if r[0]==requested]
    if len(rows)!=1:
        names=", ".join(r[0] for r in rows) or "none"
        raise RuntimeError("Expected one connected, authorized Pixel 10 Pro (found "+names+"). Connect it and rerun, or pass --serial.")
    return rows[0][0]

def model_specs(hashes):
    models = json.loads((KIT/REQUIREMENTS).read_text(encoding="utf-8"))["models"]
    specs = {entry["sha256"]:entry for entry in models.values()}
    for name, candidate in OPT_IN_MODELS.items():
        if candidate not in hashes:
            continue
        manifest = manifest_path(candidate)
        manifest_bytes = (KIT/manifest).read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != hashes[manifest]:
            raise ValueError(f"The {name} experiment manifest changed since preflight")
        spec = json.loads(manifest_bytes)
        if spec["candidate_sha256"] == hashes[COMMON]:
            raise ValueError(f"The {name} candidate and control binaries are identical")
        axes = spec["max_grid_xyz"]
        bound = spec["max_storage_buffer_range"]
        if (not isinstance(axes, list) or len(axes) != 3
                or any(type(n) is not int or not 1 <= n <= 65535 for n in axes)
                or type(bound) is not int or bound <= 0):
            raise ValueError(f"Invalid {name} experiment Vulkan requirements")
        specs[spec["candidate_sha256"]] = spec
    return specs

def json_objects(root):
    if isinstance(root, dict):
        yield root
        for value in root.values():
            yield from json_objects(value)
    elif isinstance(root, list):
        for value in root:
            yield from json_objects(value)

def read_limits(shell, gpu_name):
    # Khronos core limit guarantees allow the small cases to run even when
    # Android's optional GPU JSON report is unavailable.
    default = {"source":"Vulkan core guaranteed minimum", "maxStorageBufferRange":2**27,
               "maxComputeWorkGroupCount":[65535]*3}
    try:
        payload = json.loads(shell(["cmd","gpu","vkjson"]))
        for device in json_objects(payload):
            properties = device.get("properties", {})
            if not isinstance(properties, dict) or properties.get("deviceName") != gpu_name:
                continue
            limits = properties["limits"]
            def integer(value):
                n = int(value, 0) if isinstance(value, str) else int(value)
                if n <= 0:
                    raise ValueError("Unexpected nonpositive Vulkan limit")
                return n
            axes = [integer(n) for n in limits["maxComputeWorkGroupCount"]]
            if len(axes) != 3:
                raise ValueError("Expected three Vulkan workgroup limits")
            details = {"source":"adb shell cmd gpu vkjson", "maxStorageBufferRange":integer(limits["maxStorageBufferRange"]),
                       "maxComputeWorkGroupCount":axes}
            for obj in json_objects(device):
                for key in ("maxMemoryAllocationSize","maxBufferSize"):
                    if key in obj:
                        details[key] = integer(obj[key])
            return details
        raise ValueError("No Vulkan properties for "+gpu_name)
    except (ValueError,KeyError,TypeError,RuntimeError,subprocess.TimeoutExpired) as exc:
        return {**default,"query_issue":str(exc)[:300]}

def check_limits(limits, group):
    axes = [max(spec["max_grid_xyz"][i] for spec in group) for i in range(3)]
    if any(have < need for have, need in zip(limits["maxComputeWorkGroupCount"], axes)):
        raise ValueError(f"Workgroup grid {axes} exceeds device limit {limits['maxComputeWorkGroupCount']}")
    # A buffer backing a single descriptor must also be large enough for it.
    required = max(spec["max_storage_buffer_range"] for spec in group)
    for key in ("maxStorageBufferRange","maxMemoryAllocationSize","maxBufferSize"):
        if key in limits and limits[key] < required:
            raise ValueError(f"Requires {required:,} bytes, {key} is {limits[key]:,} ({limits['source']})")

def paired_stats(raw, count, control_arm):
    rows=[json.loads(line) for line in raw.splitlines() if line.lstrip().startswith("{")]
    if len(rows)!=1+count*4 or rows[0].get("kind")!="metadata" or rows[0].get("blocks")!=count:
        raise ValueError("Incomplete paired-run output")
    grouped=[]
    for block in range(count):
        group=rows[1+block*4:5+block*4]
        order="ABBA" if block%2==0 else "BAAB"
        values={"A":[],"B":[]}
        for pos,r in enumerate(group):
            t=r["elapsed_ns"]/1e6
            if (r["block"],r["position"],r["arm"])!=(block+1,pos+1,order[pos]) or not math.isfinite(t) or t<=0:
                raise ValueError("Invalid paired sample")
            values[r["arm"]].append(t)
        a=statistics.mean(values[control_arm])
        b=statistics.mean(values["B" if control_arm=="A" else "A"])
        grouped.append({"fp32_ms":a,"candidate_ms":b,"ms_saved":a-b,"percent_saved":100*(a-b)/a})
    return {**{k:statistics.median(v[k] for v in grouped) for k in grouped[0]},
            "faster_blocks":sum(v["ms_saved"]>0 for v in grouped), "blocks":count,"block_means":grouped}

def run_all(cases, hashes, args):
    serial=device(args.serial)
    adb=["adb","-s",serial]
    def shell(argv,timeout=180):
        return command([*adb,"shell",shlex.join(argv)],timeout)
    if shell(["getprop","ro.product.model"]).strip()!="Pixel 10 Pro" or shell(["getprop","ro.kernel.qemu"]).strip()=="1":
        raise RuntimeError("The selected device is not the physical Pixel.")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out=HERE/"results"/stamp
    out.mkdir(parents=True)
    remote="/data/local/tmp/cs521-next-"+uuid.uuid4().hex
    physical=remote+"/"
    upload={}
    files=set()
    def stage(name, local, executable=False):
        if local not in upload:
            files.add(name)
            command([*adb,"push",str(KIT/local),physical+name],600)
            if executable:
                shell(["chmod","755",physical+name])
            upload[local]=name
        return upload[local]
    def thermal(tag):
        (out/(tag+"-thermal.txt")).write_text(shell(["dumpsys","thermalservice"]),encoding="utf-8")
    report={"started_utc":stamp,"serial":serial,"remote":remote,"asset_sha256":hashes,"blocks":args.blocks,
            "protocol":"ABBA/BAAB, two warm models, batch 1, synchronous whole-model invocation; median paired percent uses FP32 as denominator",
            "tests":{}}
    print("Saving results to",out,flush=True)
    shell(["mkdir",remote])
    try:
        standalone=stage("iree-run", STANDALONE,True)
        gpu=DETECT_GPU(shell([physical+standalone,"--dump_devices=vulkan"]))
        if "PowerVR" not in gpu["name"] or "DXT-48-1536" not in gpu["name"]:
            raise RuntimeError("Unexpected physical GPU: "+gpu["name"])
        report["gpu"]=gpu
        limits=read_limits(shell,gpu["name"])
        report["vulkan_limits"]=limits
        specs=model_specs(hashes)
        save(out/"summary.json",report)
        stage("measure.sh","pixel-next/measure.sh")
        for idx,(name,(h,w),fp32,variant,inp,ref,mixed) in enumerate(cases):
            result={"width":w,"height":h,"fp32":fp32,"candidate":variant,"input":inp,"reference":ref,"precision":"mixed" if mixed else "FP32"}
            report["tests"][name]=result
            print(f"Running {name} ({w} x {h})",flush=True)
            try:
                check_limits(limits,[specs[hashes[fp32]],specs[hashes[variant]]])
                modules=[stage(name+"-"+suffix+".vmfb",path) for suffix,path in (("stock",fp32),("candidate",variant))]
                feed=stage(name+"-input.f32",inp)
                runner=stage("paired-"+str(w),PAIR[(h,w)],True)
                shape=f"1x3x{h}x{w}xf32"
                outnames=[name+"-fp32.f32",name+"-candidate.f32"]
                outputs=[]
                for module,file in zip(modules,outnames):
                    files.add(file)
                    shell([physical+standalone,"--device="+gpu["uri"],"--module="+physical+module,"--function=dbnet",
                           "--input="+shape+"=@"+physical+feed,"--output=@"+physical+file],600)
                    command([*adb,"pull",physical+file,str(out/file)],120)
                    outputs.append(probability(out/file,h,w))
                result["fp32_vs_reference"]=difference(outputs[0],probability(KIT/ref,h,w))
                result["candidate_vs_pixel_fp32"]=difference(outputs[1],outputs[0])
                result["map_sha256"]=[checksum(out/f) for f in outnames]
                if result["fp32_vs_reference"]["outside_fp32_tolerance"]:
                    raise ValueError("Pixel FP32 failed numerical check vs the independent FP32 fixture")
                if not mixed and result["candidate_vs_pixel_fp32"]["outside_fp32_tolerance"]:
                    raise ValueError("FP32 rewrite exceeded the fixture tolerance")
                if name == "transpose":
                    result["bitwise_equal_to_pixel_fp32"] = result["map_sha256"][0] == result["map_sha256"][1]
                    if not result["bitwise_equal_to_pixel_fp32"]:
                        raise ValueError("Transpose changed the FP32 probability-map bytes")
                if name in OPT_IN_MODELS:
                    result["candidate_vs_reference"] = difference(outputs[1],probability(KIT/ref,h,w))
                    checks = (result["candidate_vs_pixel_fp32"], result["candidate_vs_reference"])
                    if any(c["outside_fp32_tolerance"] or c["mask_flips_at_0.30"] for c in checks):
                        raise ValueError(f"{name} output failed the FP32 tolerance or changed a mask pixel at 0.30")
                if mixed:
                    oracle = HERE/"large"/("candidate-reference.f32" if (h,w)==LARGE else "candidate-reference-320.f32")
                    result["candidate_vs_mixed_reference"]=difference(outputs[1],probability(oracle,h,w))
                    if result["candidate_vs_mixed_reference"]["max_abs"] > 0.002:
                        raise ValueError("Mixed candidate differs from its same-precision reference by more than 0.002")
                control_arm="A" if idx%2==0 else "B"
                if control_arm=="B": modules.reverse(); outnames.reverse()
                thermal(name+"-before")
                files.update(("paired-a.f32","paired-b.f32"))
                raw=shell(["sh",physical+"measure.sh",remote,runner,gpu["uri"],*modules,*outnames,shape,feed,str(args.blocks)],max(900,args.blocks*80))
                (out/(name+"-raw.jsonl")).write_text(raw,encoding="utf-8")
                result["control_arm"]=control_arm
                result["timing"]=paired_stats(raw,args.blocks,control_arm)
                result["power_log"]=[s for s in raw.splitlines() if s.startswith("power ")]
                thermal(name+"-after")
                t=result["timing"]
                print(f"  FP32 {t['fp32_ms']:.1f} ms | candidate {t['candidate_ms']:.1f} ms | paired saving {t['percent_saved']:+.2f}% | faster {t['faster_blocks']}/{args.blocks} blocks",flush=True)
                if name in ("transpose","dot"):
                    # Publish uninstrumented paired results before the separate profiler run.
                    save(out/"summary.json", report)
                    try:
                        from transpose_trace import capture_pair
                        def pull(source, destination):
                            command([*adb, "pull", source, str(destination)], 120)
                        roles = {"fp32": upload[fp32], "candidate": upload[variant]}
                        trace = capture_pair(shell, stage, pull, remote, files, roles,
                                             gpu["uri"], shape, feed, out, experiment=name)
                        result["kernel_trace"] = trace
                        label = "Transpose" if name == "transpose" else "Final dot product"
                        print(f"  {label} shader only (instrumented): FP32 control {trace['fp32_ms']:.3f} ms | "
                              f"candidate {trace['candidate_ms']:.3f} ms", flush=True)
                    except Exception as exc:
                        result["kernel_trace"] = {"error": str(exc)}
                        print("  Kernel trace incomplete:", str(exc), flush=True)
            except (OSError,ValueError,KeyError,TypeError,RuntimeError,subprocess.TimeoutExpired) as exc:
                result["error"]=str(exc)
                print("  Incomplete:",str(exc),flush=True)
            save(out/"summary.json",report)
        tests=report["tests"]
        if all("timing" in tests.get(k,{}) for k in ("size320","size640")):
            small,large=(tests[k]["timing"] for k in ("size320","size640"))
            report["resolution_comparison"]={
                "same_image":"img_260", "candidate":"FP16 in the neck and head convolutions",
                "paired_ms_saved_320":small["ms_saved"], "paired_ms_saved_640":large["ms_saved"],
                "paired_percent_saved_320":small["percent_saved"], "paired_percent_saved_640":large["percent_saved"],
            }
            print(f"Same photo, paired FP16 savings: {small['percent_saved']:+.2f}% at 320 vs {large['percent_saved']:+.2f}% at 640.")
    finally:
        try:
            if files:
                shell(["rm","-f",*[physical+f for f in sorted(files)]])
            shell(["rmdir",remote])
            report["device_cleanup"]="complete"
        except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
            report["device_cleanup"]="interrupted: "+str(exc)
        save(out/"summary.json",report)
    print("Report:",out/"summary.json")
    return int(report["device_cleanup"] != "complete" or any("error" in result for result in report["tests"].values()))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="verify the files without using ADB")
    parser.add_argument("--only",choices=["head","stage4","resolution",*OPT_IN_MODELS])
    parser.add_argument("--serial")
    parser.add_argument("--blocks",type=int,default=12,choices=range(2,101,2),metavar="EVEN_2_TO_100")
    args=parser.parse_args()
    cases=[c for c in CASES if not args.only or c[0]==args.only or (args.only=="resolution" and c[0].startswith("size"))]
    if args.only in OPT_IN_MODELS:
        cases = [(args.only, SMALL, COMMON, OPT_IN_MODELS[args.only], "input.f32", "reference.f32", False)]
    hashes=preflight(cases)
    if args.check:
        print(f"Verified {len(hashes)} assets for {len(cases)} comparisons, no device needed.")
        return 0
    return run_all(cases,hashes,args)

if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.TimeoutExpired) as err:
        sys.exit(str(err))
