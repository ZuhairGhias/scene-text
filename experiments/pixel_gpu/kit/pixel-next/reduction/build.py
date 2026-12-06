"""Build and validate the 8-lane FP32 dot-product experiment for DBNet's final head (WSL)."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
# The previous FP32 experiment provides the same pinned source/control audit and SPIR-V validator.
spec = importlib.util.spec_from_file_location("tile_build", HERE.parent/"transpose/build.py")
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
SITE = "dbnet_dispatch_92"
KEY = SITE + "_vulkan_spirv_fb.fb"
DOT = 256
ROWS = 61440
LANES_PER_ROW = 8
ROWS_PER_GROUP = 8
GROUPS = ROWS // ROWS_PER_GROUP
ARENA_INPUT_VEC_OFFSET = 2285600
WEIGHT_VEC_OFFSET = 11748544 // 4
VEC = common.VECBUF
SCALAR = common.BUF
SHARED = "!spirv.ptr<!spirv.array<64 x f32>, Workgroup>"


def shader_body():
    lines = [f"%c{v} = spirv.Constant {v} : i32" for v in
             sorted({0, 1, 2, 3, 4, 5, 6, 7, 8, 64, *range(0,64,8), ARENA_INPUT_VEC_OFFSET, WEIGHT_VEC_OFFSET})]
    lines += [
        "%zero = spirv.Constant 0.0 : f32",
        f"%src = spirv.mlir.addressof @__resource_var_0_0_ : {VEC}",
        f"%weights = spirv.mlir.addressof @__resource_var_0_1_ : {VEC}",
        f"%dst = spirv.mlir.addressof @__resource_var_0_2_ : {SCALAR}",
        f"%scratch = spirv.mlir.addressof @csPartial : {SHARED}",
        "%lp = spirv.mlir.addressof @__builtin__LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>",
        '%lv = spirv.Load "Input" %lp : vector<3xi32>',
        "%lane = spirv.CompositeExtract %lv[0 : i32] : vector<3xi32>",
        "%gp = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>",
        '%gv = spirv.Load "Input" %gp : vector<3xi32>',
        "%group = spirv.CompositeExtract %gv[0 : i32] : vector<3xi32>",
        "%rowLocal = spirv.UDiv %lane, %c8 : i32",
        "%laneInRow = spirv.UMod %lane, %c8 : i32",
        "%firstRow = spirv.IMul %group, %c8 : i32",
        "%row = spirv.IAdd %firstRow, %rowLocal : i32",
        "%rowOffset = spirv.IMul %row, %c64 : i32",
        f"%srcRow = spirv.IAdd %rowOffset, %c{ARENA_INPUT_VEC_OFFSET} : i32",
    ]
    acc = "%zero"
    # Each set of 8 lanes reads eight adjacent vec4 chunks of one row per iteration.
    # Numerical order differs from the stock 256-term chain. All products and sums remain FP32.
    for step in range(8):
        lines += [
            f"%k{step} = spirv.IAdd %laneInRow, %c{8*step} : i32",
            f"%a{step} = spirv.IAdd %srcRow, %k{step} : i32",
            f"%w{step} = spirv.IAdd %c{WEIGHT_VEC_OFFSET}, %k{step} : i32",
            f"%ap{step} = spirv.AccessChain %src[%c0, %a{step}] : {VEC}, i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>",
            f"%wp{step} = spirv.AccessChain %weights[%c0, %w{step}] : {VEC}, i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>",
            f'%av{step} = spirv.Load "StorageBuffer" %ap{step} : vector<4xf32>',
            f'%wv{step} = spirv.Load "StorageBuffer" %wp{step} : vector<4xf32>',
        ]
        for i in range(4):
            t=step*4+i
            lines.extend([f"%v{t} = spirv.CompositeExtract %av{step}[{i} : i32] : vector<4xf32>",
                          f"%b{t} = spirv.CompositeExtract %wv{step}[{i} : i32] : vector<4xf32>",
                          f"%sum{t} = spirv.GL.Fma %v{t}, %b{t}, {acc} : f32"])
            acc=f"%sum{t}"
    lines += [
        f"%part = spirv.AccessChain %scratch[%lane] : {SHARED}, i32 -> !spirv.ptr<f32, Workgroup>",
        f'spirv.Store "Workgroup" %part, {acc} : f32',
        'spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>',
        "%leader = spirv.IEqual %laneInRow, %c0 : i32",
        "spirv.mlir.selection {",
        "  spirv.BranchConditional %leader, ^write, ^end",
        "^write:",
    ]
    for i in range(8):
        lines += [f"  %ix{i} = spirv.IAdd %lane, %c{i} : i32",
                  f"  %sp{i} = spirv.AccessChain %scratch[%ix{i}] : {SHARED}, i32 -> !spirv.ptr<f32, Workgroup>",
                  f'  %p{i} = spirv.Load "Workgroup" %sp{i} : f32']
    parts=[f"%p{i}" for i in range(8)]
    stage=0
    while len(parts)>1:
        next_parts=[]
        for i in range(0,len(parts),2):
            v=f"%tree{stage}_{i}"
            lines.append(f"  {v} = spirv.FAdd {parts[i]}, {parts[i+1]} : f32")
            next_parts.append(v)
        stage+=1
        parts=next_parts
    lines += [f"  %op = spirv.AccessChain %dst[%c0, %row] : {SCALAR}, i32, i32 -> !spirv.ptr<f32, StorageBuffer>",
              f'  spirv.Store "StorageBuffer" %op, {parts[0]} : f32',
              "  spirv.Branch ^end", "^end:", "  spirv.mlir.merge", "}", "spirv.Return"]
    return "".join("            "+line+"\n" for line in lines)


def override(original):
    begin=original.index("  hal.executable private @dbnet_dispatch_92 {")
    end=original.index("  hal.executable private @dbnet_dispatch_93 {",begin)
    block=original[begin:end]
    assert block.count("spirv.func @dbnet_dispatch_92_matmul_61440x1x256_f32")==1
    for match in ("spirv.Constant 11748544 : i32","spirv.Constant 2285600 : i32",
                  '%c240 = arith.constant 240 : index',"%22, %cst256_i32 : i32"):
        assert block.count(match)==1,match
    block=block.replace("%c240 = arith.constant 240 : index","%c240 = arith.constant 7680 : index")
    weight_decl="spirv.GlobalVariable @__resource_var_0_1_ bind(0, 1) : "
    assert block.count(weight_decl+SCALAR)==1
    block=block.replace(weight_decl+SCALAR,weight_decl+VEC)
    body=block.index("            %cst11748547_i32")
    finish=block.index("            spirv.Return\n",body)+len("            spirv.Return\n")
    block=block[:body]+shader_body()+block[finish:]
    decl=block.index("          spirv.func @")
    block=block[:decl]+"          spirv.GlobalVariable @csPartial : "+SHARED+"\n"+block[decl:]
    return original[:begin]+block+original[end:]


def audit_indices():
    groups=np.arange(GROUPS,dtype=np.int32)[:,None]
    lanes=np.arange(64,dtype=np.int32)[None,:]
    rows=groups*8+lanes//8
    assert np.array_equal(rows[:,::8].ravel(),np.arange(ROWS))
    coverage=np.empty((8,8,4),dtype=np.int32)
    for step in range(8):
        for lane in range(8):
            coverage[step,lane,:]=(step*8+lane)*4+np.arange(4)
    assert np.array_equal(coverage.ravel(),np.arange(DOT))
    assert int(rows.max()*64 + coverage.max()//4)==ROWS*64-1
    assert int(rows.min())==0


def build(work,cached,verify_only):
    assert common.sha(common.SRC)==common.SOURCE_SHA and common.sha(common.CONTROL)==common.CONTROL_SHA
    if cached:
        original=cached.read_text()
    else:
        targets=work/"stock.mlir"
        subprocess.run([common.CP,common.SRC,*common.FLAGS,"--compile-to=executable-targets","-o",targets],check=True)
        original,_=common.remap(targets.read_text())
    assert hashlib.sha256(original.encode()).hexdigest()==common.BOUNDED_SHA
    rewritten=work/"candidate.mlir"
    rewritten.write_text(override(original));del original
    module=work/"candidate.vmfb"
    with rewritten.open("rb") as f:
        subprocess.run([common.CP,"-","--compile-from=executable-targets",common.FLAGS[0],"-o",module],stdin=f,check=True)
    base_spv,base_consts=common.payloads(common.CONTROL)
    spv,consts=common.payloads(module)
    assert base_consts==consts and set(spv)==set(base_spv)
    assert [name for name in spv if spv[name]!=base_spv[name]]==[KEY]
    valid=common.check_spirv(spv[KEY])
    old=common.disassemble(common.CONTROL,work/"stock.dis")
    calls=common.disassemble(module,work/"candidate.dis")
    assert len(old)==len(calls)==94 and old[:92]+old[93:]==calls[:92]+calls[93:]
    assert old[92]["grid"]==[240,1,1] and calls[92]["grid"]==[GROUPS,1,1]
    assert old[92]["binding_sizes"]==calls[92]["binding_sizes"]
    audit_indices()
    env={**os.environ,"VK_DRIVER_FILES":"/usr/share/vulkan/icd.d/lvp_icd.json","LP_NUM_THREADS":"4"}
    runner=common.CP.parent/"iree-run-module"
    assert "llvmpipe" in subprocess.check_output([runner,"--dump_devices=vulkan"],env=env,text=True).lower()
    quality={}
    for key,data,ref in [("frozen",KIT/"input.f32",KIT/"reference.f32"),
                        ("img260",HERE.parent/"large/input-320.f32",HERE.parent/"large/reference-320.f32")]:
        output=[]
        for variant,mod in (("control",common.CONTROL),("candidate",module)):
            target=work/(variant+".f32")
            subprocess.run([runner,"--device=vulkan","--module="+str(mod),"--function=dbnet",
                            "--input=1x3x192x320xf32=@"+str(data),"--output=@"+str(target)],env=env,check=True,capture_output=True)
            output.append(np.fromfile(target,"<f4"))
        a,b=output
        reference=np.fromfile(ref,"<f4")
        q={}
        for label,x in (("control",a),("reference",reference)):
            assert b.shape==x.shape==(61440,) and np.isfinite(b).all() and np.allclose(b,x,atol=1e-4,rtol=1e-4)
            mask_flips=int(np.count_nonzero((b>np.float32(.30))!=(x>np.float32(.30))))
            assert mask_flips==0,(key,label,mask_flips)
            q[label]={"max_abs":float(np.max(np.abs(b-x))),"different_floats":int(np.count_nonzero(b!=x)),
                      "mask_flips_at_0.30":mask_flips}
        quality[key]={"input_sha256":common.sha(data),"candidate_sha256":common.sha(work/"candidate.f32"),"vs":q}
    rec={"candidate_sha256":common.sha(module),"control_sha256":common.CONTROL_SHA,"source_sha256":common.SOURCE_SHA,
         "compiler":subprocess.check_output([common.CP,"--version"],text=True).strip(),"bounded_ir_sha256":common.BOUNDED_SHA,
         "max_grid_xyz":[max(d["grid"][i] for d in calls) for i in range(3)],
         "max_storage_buffer_range":max(n for d in calls for n in d["binding_sizes"]),
         "changed_shader":KEY,"unchanged_shader_count":len(spv)-1,"unchanged_parameters":consts,
         "control_shader_sha256":hashlib.sha256(base_spv[KEY]).hexdigest(),"candidate_shader_sha256":hashlib.sha256(spv[KEY]).hexdigest(),
         "dispatch_count":len(calls),"inputs_per_dot_product":DOT,"output_rows":ROWS,"static_input_weight_pairs_checked":ROWS*DOT,
         "control_workgroups":[240,1,1],"candidate_workgroups":[GROUPS,1,1],"workgroup_size":[64,1,1],
         "lanes_per_row":8,"rows_per_group":8,"fmas_per_lane":32,"shared_bytes":256,"fp32_tree_adds_per_row":7,
         "spirv_validation":valid,"host_checks":quality,"physical_timing":"pending"}
    if verify_only:
        assert common.sha(HERE/"head.vmfb")==rec["candidate_sha256"] and json.loads((HERE/"manifest.json").read_text())==rec
    else:
        p=HERE/"head.vmfb.partial";shutil.copyfile(module,p);p.replace(HERE/"head.vmfb")
        p=HERE/"manifest.json.partial";p.write_text(json.dumps(rec,indent=2)+"\n");p.replace(HERE/"manifest.json")
    print(json.dumps(rec))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bounded-ir",type=Path)
    ap.add_argument("--verify-only",action="store_true")
    args=ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="cs521-dot-reduction-") as tmp:
        build(Path(tmp),args.bounded_ir,args.verify_only)

