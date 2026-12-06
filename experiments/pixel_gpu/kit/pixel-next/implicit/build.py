"""Build and audit the implicit FP32 neck convolution for the 320 x 192 CS 521 test (WSL)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
KIT = NEXT.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(NEXT / "large"))
from legalize_grid import grids_in_vm, remap
sys.path.insert(0, str(NEXT / "stage4"))
from build_stage4 import payloads

TOOLS = Path.home() / "workspaces/cs521-scene-text/.venv/bin"
SOURCE = Path.home() / "workspaces/cs521-dbnet-cpu-traces/artifacts/cpu_dispatch/fixture/android-knob0.mlir"
CONTROL = NEXT / "legal320/stock.vmfb"
SOURCE_SHA = "14b5aa24ab4d3a4bf5bfac9bc133ac3f549e8d6e80d5f43aa37a1beeb3050627"
CONTROL_SHA = "98bed287f0d010265a8bd2fe52752886f827d46a185cf7caeb8d2fe7ef6c492f"
SHADER_KEY = "dbnet_dispatch_68_vulkan_spirv_fb.fb"
GATHER = "stream.cmd.dispatch @dbnet_dispatch_67::"
PAD_OFFSET = 11059200
PATCH_OFFSET = 15257600
W = 80
PAD_W = 82
CHANNELS = 256
K = 9 * CHANNELS
VEC = 4

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def checked_replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Unexpected pinned IR at " + before[:80])
    return text.replace(before, after)

def direct_shader(original):
    # Each lane holds 8 adjacent output positions. Eight divides both the
    # output width (80) and the workgroup's 64 positions, so no span wraps.
    start = original.index("              %173 = spirv.IMul")
    end = original.index("              %178 = spirv.IAdd", start)
    assert "%1, %cst4608_i32" in original[start:end]
    assert "%5, %cst36864_i32" in original[start:end]
    assert "%176 = spirv.UDiv %155, %cst4_i32" in original[start:end]
    for token in ("%1 = spirv.CompositeExtract %0[1 : i32]",
                  "%5 = spirv.CompositeExtract %4[0 : i32]",
                  "%357 = spirv.IAdd %155, %cst4_i32"):
        assert original.count(token) == 1
    # Out-of-loop base in the padded source, measured in vec4 units.
    precalc = [
        "%csEight = spirv.Constant 8 : i32", "%csSixtyFour = spirv.Constant 64 : i32",
        "%csWidth = spirv.Constant 80 : i32", "%csTwo = spirv.Constant 2 : i32",
        "%csThree = spirv.Constant 3 : i32", "%csRowExtra = spirv.Constant 79 : i32",
        "%csChannels = spirv.Constant 256 : i32",
        "%csWorkgroup = spirv.IMul %5, %csSixtyFour : i32",
        "%csLane = spirv.IMul %1, %csEight : i32",
        "%csPos = spirv.IAdd %csWorkgroup, %csLane : i32",
        "%csY = spirv.UDiv %csPos, %csWidth : i32",
        "%csBlankColumns = spirv.IMul %csY, %csTwo : i32",
        "%csPosPadded = spirv.IAdd %csPos, %csBlankColumns : i32",
        "%csVecBase = spirv.IMul %csPosPadded, %csSixtyFour : i32",
    ]
    # tap = ky*3+kx. Its source offset in pixels is tap+(82-3)*ky.
    # %155 is the original K-loop induction variable; keep all FP32 FMAs.
    inside = [
        "%csTap = spirv.UDiv %155, %csChannels : i32",
        "%csKY = spirv.UDiv %csTap, %csThree : i32",
        "%csGap = spirv.IMul %csKY, %csRowExtra : i32",
        "%csPixelOffset = spirv.IAdd %csTap, %csGap : i32",
        "%csTapOffset = spirv.IMul %csPixelOffset, %csSixtyFour : i32",
        "%csChannel = spirv.UMod %155, %csChannels : i32",
        "%csChannelVec = spirv.UDiv %csChannel, %cst4_i32 : i32",
        "%csDynamic = spirv.IAdd %csTapOffset, %csChannelVec : i32",
        "%177 = spirv.IAdd %csVecBase, %csDynamic : i32",
    ]
    shader = original[:start] + "".join("              "+l+"\n" for l in inside) + original[end:]
    loop = "            spirv.mlir.loop {"
    shader = checked_replace(shader, loop, "".join("            "+l+"\n" for l in precalc)+loop)
    for n in range(8):
        old = PATCH_OFFSET // 16 + n * (K // VEC)
        new = PAD_OFFSET // 16 + n * (CHANNELS // VEC)
        # Replace the vec4 base for exactly one row and its sole use.
        assert shader.count(f"%cst{old}_i32") == 2
        shader = shader.replace(f"%cst{old}_i32",f"%csInputRow{n}")
        shader = checked_replace(shader, f"%csInputRow{n} = spirv.Constant {old} : i32",
                                 f"%csInputRow{n} = spirv.Constant {new} : i32")
    math_lines = lambda x:[l for l in x.splitlines() if "spirv.GL.Fma" in l]
    assert math_lines(original)==math_lines(shader) and len(math_lines(shader))==64
    return shader

def fuse(ir):
    start = ir.index("  hal.executable private @dbnet_dispatch_68 {")
    end = ir.index("  hal.executable private @dbnet_dispatch_69 {",start)
    original = ir[start:end]
    candidate = ir[:start] + direct_shader(original) + ir[end:]
    pattern = re.compile(r"^      stream.cmd.dispatch @dbnet_dispatch_67::[^\n]*"
                         r"\(%c11059200_i32, %c15257600_i32 : i32, i32\) \{\n"
                         r"        ro %arg4\[%c0 for %c99484160\][^\n]*,\n"
                         r"        wo %arg4\[%c0 for %c99484160\][^\n]*\n      \}\n",re.M)
    candidate,count=pattern.subn("",candidate)
    assert count==1 and ir.count(GATHER)==2 and candidate.count(GATHER)==1
    assert re.search(r"@dbnet_dispatch_67::[^\n]*\(%c8908800_i32, %c13107200_i32",candidate)
    return candidate

def audit_indices():
    # Exhaustively check the entire 3x3 gather at every vector-load position.
    k = np.arange(0, K, VEC, dtype=np.int64)
    tap = k//CHANNELS
    for base in range(0, 48*W, 8):
        for n in range(8):
            pos = base+n
            expected = (((pos//W + tap//3)*PAD_W + pos%W + tap%3)*CHANNELS + k%CHANNELS)//VEC
            actual = ((base + 2*(base//W) + n + tap + 79*(tap//3))*(CHANNELS//VEC)
                      + (k%CHANNELS)//VEC)
            assert np.array_equal(actual,expected) and actual.min()>=0 and actual.max()<50*82*64
    return 48*W*K//VEC

def disassemble(module,path):
    with path.open("w") as f:
        subprocess.run([TOOLS/"iree-dump-module","--output=disassembly",module],check=True,stdout=f)
    return grids_in_vm(path)

def run(module,input_path,out):
    env = {**os.environ,"VK_DRIVER_FILES":"/usr/share/vulkan/icd.d/lvp_icd.json"}
    subprocess.run([TOOLS/"iree-run-module","--device=vulkan","--module="+str(module),"--function=dbnet",
                    "--input=1x3x192x320xf32=@"+str(input_path),"--output=@"+str(out)],env=env,check=True)

def compile_and_validate(work,cached,verify_only=False):
    assert digest(SOURCE)==SOURCE_SHA and digest(CONTROL)==CONTROL_SHA
    flags=["--iree-hal-target-backends=vulkan-spirv","--iree-global-opt-use-im2col-for-convs"]
    if cached is None:
        targets=work/"stock-targets.mlir"
        subprocess.run([TOOLS/"iree-compile",SOURCE,*flags,"--compile-to=executable-targets","-o",targets],check=True)
        bounded,_=remap(targets.read_text())
    else:
        bounded=cached.read_text()
    bounded_sha=hashlib.sha256(bounded.encode()).hexdigest()
    local=work/"candidate.mlir"
    local.write_text(fuse(bounded));del bounded
    model=work/"candidate.vmfb"
    with local.open("rb") as stream:
        subprocess.run([TOOLS/"iree-compile","-","--compile-from=executable-targets",flags[0],"-o",model],
                       stdin=stream,check=True)
    original_spv,params=payloads(CONTROL)
    new_spv,new_params=payloads(model)
    assert original_spv.keys()==new_spv.keys() and params==new_params
    assert [k for k in new_spv if new_spv[k]!=original_spv[k]]==[SHADER_KEY]
    control_calls=disassemble(CONTROL,work/"control.dis")
    calls=disassemble(model,work/"candidate.dis")
    assert len(control_calls)==94 and len(calls)==93
    assert control_calls[67]["grid"]==[46080,3,1] and control_calls[68]["grid"]==[60,1,1]
    assert calls==control_calls[:67]+control_calls[68:]
    axes=[max(d["grid"][i] for d in calls) for i in range(3)]
    max_binding=max(s for d in calls for s in d["binding_sizes"])
    quality={}
    for name,inp,ref in [("frozen",KIT/"input.f32",KIT/"reference.f32"),
                         ("img260",NEXT/"large/input-320.f32",NEXT/"large/reference-320.f32")]:
        output=work/(name+"-new.f32");base=work/(name+"-old.f32")
        run(CONTROL,inp,base);run(model,inp,output)
        a=np.fromfile(output,"<f4");b=np.fromfile(ref,"<f4")
        assert digest(base)==digest(output) and a.size==b.size==61440 and np.isfinite(a).all()
        assert np.allclose(a,b,atol=1e-4,rtol=1e-4) and np.array_equal(a>.3,b>.3)
        quality[name]={"input_sha256":digest(inp),"map_sha256":digest(output),"bitwise_equal_to_control":True,
                       "max_abs_vs_reference":float(np.max(abs(a-b))),"threshold_flips_vs_reference":0}
    rec={"candidate_sha256":digest(model),"control_sha256":CONTROL_SHA,"source_sha256":SOURCE_SHA,
         "bounded_ir_sha256":bounded_sha,"compiler_version":subprocess.check_output([TOOLS/"iree-compile","--version"],text=True).strip(),
         "max_grid_xyz":axes,"max_storage_buffer_range":max_binding,"removed_launches":[{"stock_launch":67,"grid":[46080,3,1]}],
         "control_launch_count":len(control_calls),"candidate_launch_count":len(calls),"changed_shader":SHADER_KEY,
         "unchanged_shader_count":len(new_spv)-1,"unchanged_nonshader_payloads":params,
         "control_shader_sha256":hashlib.sha256(original_spv[SHADER_KEY]).hexdigest(),
         "candidate_shader_sha256":hashlib.sha256(new_spv[SHADER_KEY]).hexdigest(),
         "fma_instructions_unchanged":64,"geometry":{"positions":3840,"output_channels":64,"reduction_k":2304,
              "workgroup_size":[8,8,1],"workgroup_count":[60,1,1],"vec4_addresses_checked":audit_indices()},
         "removed_patch_bytes":48*80*3*3*256*4,
         "concurrent_lifetime":{"source_interval_bytes":[11059200,15257600],"site68_output_interval_bytes":[1044480,2027520],
                "site69_write_interval_bytes":[4976640,5959680],"parallel_fill_interval_bytes":[7127040,8245248]},
         "host_checks":quality,"physical_timing":"pending"}
    if verify_only:
        assert digest(model)==digest(HERE/"neck.vmfb"), "The independently built VMFB differs from the published artifact"
        assert rec==json.loads((HERE/"manifest.json").read_text()), "The independently derived audit differs"
        print("Verified reproducible module and manifest", digest(model))
        return
    part=HERE/"neck.vmfb.partial";shutil.copyfile(model,part);part.replace(HERE/"neck.vmfb")
    f=HERE/"manifest.json.partial";f.write_text(json.dumps(rec,indent=2)+"\n");f.replace(HERE/"manifest.json")
    print(json.dumps(rec,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounded-ir",type=Path,help="use a cached terminal IR from the legal 320-pixel build")
    parser.add_argument("--verify-only",action="store_true",help="verify the published VMFB and audit without overwriting either")
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cs521-neck-implicit-") as temp:
        compile_and_validate(Path(temp),args.bounded_ir,args.verify_only)

