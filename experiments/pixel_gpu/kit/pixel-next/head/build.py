"""Rebuild the two-upsample FP32 candidate on the pinned stock global-im2col baseline."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
WORK = Path.home() / "workspaces"
VENV = WORK / "cs521-scene-text/.venv/bin"
COMPILER = VENV / "iree-compile"
RUNNER = VENV / "iree-run-module"
SOURCE = WORK / "cs521-dbnet-cpu-traces/artifacts/cpu_dispatch/fixture/android-knob0.mlir"
FLAGS = ["--iree-hal-target-backends=vulkan-spirv", "--iree-global-opt-use-im2col-for-convs"]
STOCK_SHA = "79283c24b4e81b6306db99f05301a09522b63042edb7e64f25ddc796153d9c8e"
def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
def save(name, data):
    path = HERE / name
    staging = HERE / (name+".part")
    staging.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    staging.replace(path)
def metrics(source, ref):
    diff = np.abs(source.astype(np.float64)-ref)
    return {"values":int(source.size),"nonfinite":int(np.count_nonzero(~np.isfinite(source))),
            "max_abs":float(diff.max()),"mean_abs":float(diff.mean()),
            "outside_atol_rtol_1e-4":int(np.count_nonzero(diff>1e-4+1e-4*np.abs(ref.astype(np.float64)))),
            "mask_flips_above_0p3":int(np.count_nonzero((source>np.float32(.3))!=(ref>np.float32(.3)))),
            "bitwise_differences":int(np.count_nonzero(source.view(np.uint32)!=ref.view(np.uint32)))}
def main():
    assert digest(SOURCE)=="14b5aa24ab4d3a4bf5bfac9bc133ac3f549e8d6e80d5f43aa37a1beeb3050627"
    assert digest(HERE/"phase_conv.py")=="8abd46612f0612be3d27a890c81fc37e9ad745e6f6ded544e75768344311fb6b"
    assert digest(KIT/"input.f32")=="4aa3aaac2ca701c0527c3fd629f15566dab856f86fcb71f9536007f01b1d5bb0"
    assert digest(KIT/"reference.f32")=="05b2470ac735b676cd27cc7fcce46b6f6888070edf9b858d68e00fb979cce085"
    version=subprocess.check_output([COMPILER,"--version"],text=True).strip()
    assert "89ece87b89852100c0a4ac3d515e14842d090967" in version
    sys.dont_write_bytecode=True
    from phase_conv import rewrite, CONV
    with tempfile.TemporaryDirectory(prefix="cs521-head-phase-") as temp:
        tmp=Path(temp)
        changed=tmp/"head-phase.mlir"
        rewrite(SOURCE,changed)
        with SOURCE.open() as source:
            sites=[{k:m[k] for k in ("out","input","weight","ci","co","h","w","oh","ow")}
                   for line in source if "lhs_dilate = [2, 2]" in line and (m:=CONV.fullmatch(line.rstrip()))]
        assert [s["out"] for s in sites]==["%153","%162"]
        def build(name,source):
            spv=tmp/(name+"-shaders");spv.mkdir()
            mod=tmp/(name+".vmfb")
            subprocess.run([COMPILER,source,*FLAGS,"--iree-hal-dump-executable-binaries-to="+str(spv),"-o",mod],check=True)
            return mod,{p.name:digest(p) for p in spv.glob("*.spv")}
        with ThreadPoolExecutor(max_workers=2) as pool:
            stock=pool.submit(build,"stock",SOURCE)
            head=pool.submit(build,"head-phase",changed)
            base,old_shaders=stock.result()
            candidate,new_shaders=head.result()
        assert digest(base)==STOCK_SHA
        assert old_shaders==json.loads((KIT/"pixel-baselines/stock-im2col.json").read_text())["executable_blobs_sha256"]
        before=set(old_shaders.values());after=set(new_shaders.values())
        assert digest(candidate)!=STOCK_SHA and len(after-before)>0
        target=HERE/"head-phase.vmfb"
        if target.exists(): assert digest(candidate)==digest(target)
        else: shutil.copyfile(candidate,target)
        info={"candidate":"head-phase","fixture_source":str(SOURCE),"compiler":version,"flags":FLAGS,"precision":"FP32",
              "source_sha256":digest(SOURCE),"phase_source_sha256":digest(changed),"helper_sha256":digest(HERE/"phase_conv.py"),
              "candidate_module_sha256":digest(target),"reproduced_stock_module_sha256":digest(base),
              "unchanged_vulkan_shader_digests":len(before&after),"stock_shader_count":len(old_shaders),
              "candidate_shader_count":len(new_shaders),"sites":sites,
              "mechanism":"For each stride-2, nonoverlapping 2x2 transposed convolution, compute four phase channels per output channel at input resolution, then interleave. Preserve bias, batchnorm, sigmoid and every other graph operation.",
              "reproduction":"Run the pinned WSL Python environment on build.py inside this folder; source path and hashes are checked."}
        save("manifest.json",info)
        print("READY",target,digest(target),"shaders",len(old_shaders),len(new_shaders),len(before&after),flush=True)
        env={**os.environ,"VK_ICD_FILENAMES":"/usr/share/vulkan/icd.d/lvp_icd.json"}
        devices=subprocess.check_output([RUNNER,"--dump_devices=vulkan"],env=env,text=True,stderr=subprocess.STDOUT)
        assert "llvmpipe" in devices.lower()
        ref=np.fromfile(KIT/"reference.f32",np.float32)
        assert ref.size==61440
        values={}; hashes={}
        for name,path in [("stock",base),("head-phase",candidate)]:
            raw=tmp/(name+".f32")
            subprocess.run([RUNNER,"--device=vulkan","--module="+str(path),"--function=dbnet",
                            "--input=1x3x192x320xf32=@"+str(KIT/"input.f32"),"--output=@"+str(raw)],
                           env=env,check=True,capture_output=True)
            values[name]=np.fromfile(raw,np.float32);hashes[name]=digest(raw)
            assert values[name].size==61440 and np.isfinite(values[name]).all()
        result={"device":"WSL CPU-only Vulkan llvmpipe","device_details":devices.splitlines()[:18],"scope":"One frozen fixture; output agreement only",
                "input_sha256":digest(KIT/"input.f32"),"reference_sha256":digest(KIT/"reference.f32"),"output_sha256":hashes,
                "stock_vs_reference":metrics(values["stock"],ref),"candidate_vs_reference":metrics(values["head-phase"],ref),
                "candidate_vs_stock":metrics(values["head-phase"],values["stock"])}
        save("software-quality.json",result)
        print("QUALITY",json.dumps(result["candidate_vs_reference"]),json.dumps(result["candidate_vs_stock"]),flush=True)
if __name__=="__main__": main()
