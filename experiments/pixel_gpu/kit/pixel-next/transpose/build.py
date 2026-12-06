"""Build the isolated 16x16 FP32 transpose experiment with the existing CS 521 WSL toolchain."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
KIT = NEXT.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(NEXT / "legal320"))
from prepare import CP, FLAGS, SRC
sys.path.insert(0, str(NEXT / "large"))
from legalize_grid import grids_in_vm, remap
sys.path.insert(0, str(NEXT / "stage4"))
from build_stage4 import payloads

CONTROL = NEXT / "legal320/stock.vmfb"
CONTROL_SHA = "98bed287f0d010265a8bd2fe52752886f827d46a185cf7caeb8d2fe7ef6c492f"
BOUNDED_SHA = "0df41cc2bdccf1b2879f2b1025e04d243261c4f6d6c919b686cd6c932065c30f"
SOURCE_SHA = "14b5aa24ab4d3a4bf5bfac9bc133ac3f549e8d6e80d5f43aa37a1beeb3050627"
SITE = "dbnet_dispatch_83"
KEY = SITE + "_vulkan_spirv_fb.fb"
IN_VEC_BASE = 65280
OUT_FLOAT_BASE = 1244160
ROWS, COLS, TILE, PITCH = 256, 3840, 16, 17
GROUPS = ROWS * COLS // (TILE ** 2)
SHARED = "!spirv.ptr<!spirv.array<272 x f32>, Workgroup>"
VECBUF = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>"
BUF = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def shader_body():
    # Each group covers one input tile. For the load phase, lanes 0..3
    # cover four adjacent float4 vectors of a row, repeated across 16 rows.
    lines = [f"%k{n} = spirv.Constant {n} : i32" for n in
             (0, 1, 2, 3, 4, 8, 12, 16, 17, 240, 256, 960, IN_VEC_BASE, OUT_FLOAT_BASE)]
    lines.extend([
        f"%src = spirv.mlir.addressof @__resource_var_0_0_ : {VECBUF}",
        f"%dst = spirv.mlir.addressof @__resource_var_0_1_ : {BUF}",
        f"%tile = spirv.mlir.addressof @cs521_Tile : {SHARED}",
        "%lp = spirv.mlir.addressof @__builtin__LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>",
        '%lv = spirv.Load "Input" %lp : vector<3xi32>',
        "%lane = spirv.CompositeExtract %lv[0 : i32] : vector<3xi32>",
        "%gp = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>",
        '%gv = spirv.Load "Input" %gp : vector<3xi32>',
        "%grp = spirv.CompositeExtract %gv[0 : i32] : vector<3xi32>",
        "%tileRow = spirv.UDiv %grp, %k240 : i32",
        "%tileCol = spirv.UMod %grp, %k240 : i32",
        "%rowOrigin = spirv.IMul %tileRow, %k16 : i32",
        "%colOrigin = spirv.IMul %tileCol, %k16 : i32",
        "%readRow = spirv.UDiv %lane, %k4 : i32",
        "%readVec = spirv.UMod %lane, %k4 : i32",
        "%inRow = spirv.IAdd %rowOrigin, %readRow : i32",
        "%inRowOffset = spirv.IMul %inRow, %k960 : i32",
        "%tileVec = spirv.IMul %tileCol, %k4 : i32",
        "%inColVec = spirv.IAdd %tileVec, %readVec : i32",
        "%inIndex = spirv.IAdd %inRowOffset, %inColVec : i32",
        f"%inAddr = spirv.IAdd %inIndex, %k{IN_VEC_BASE} : i32",
        f"%inPtr = spirv.AccessChain %src[%k0, %inAddr] : {VECBUF}, i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>",
        '%v = spirv.Load "StorageBuffer" %inPtr : vector<4xf32>',
        "%tileRowOffset = spirv.IMul %readRow, %k17 : i32",
        "%readCol = spirv.IMul %readVec, %k4 : i32",
        "%shBase = spirv.IAdd %tileRowOffset, %readCol : i32",
    ])
    for i in range(4):
        lines.extend([
            f"%val{i} = spirv.CompositeExtract %v[{i} : i32] : vector<4xf32>",
            f"%shIndex{i} = spirv.IAdd %shBase, %k{i} : i32",
            f"%shPtr{i} = spirv.AccessChain %tile[%shIndex{i}] : {SHARED}, i32 -> !spirv.ptr<f32, Workgroup>",
            f'spirv.Store "Workgroup" %shPtr{i}, %val{i} : f32',
        ])
    # All invocations reach the barrier. Afterwards, each set of 16
    # adjacent lanes writes consecutive floats to an output row.
    lines.extend([
        'spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>',
        "%writeX = spirv.UMod %lane, %k16 : i32",
        "%writeY0 = spirv.UDiv %lane, %k16 : i32",
        "%shReadRow = spirv.IMul %writeX, %k17 : i32",
        "%outCol = spirv.IAdd %rowOrigin, %writeX : i32",
    ])
    for i in range(4):
        lines.extend([
            f"%writeY{i}a = spirv.IAdd %writeY0, %k{4*i} : i32",
            f"%shRead{i} = spirv.IAdd %shReadRow, %writeY{i}a : i32",
            f"%readPtr{i} = spirv.AccessChain %tile[%shRead{i}] : {SHARED}, i32 -> !spirv.ptr<f32, Workgroup>",
            f'%outVal{i} = spirv.Load "Workgroup" %readPtr{i} : f32',
            f"%outRow{i} = spirv.IAdd %colOrigin, %writeY{i}a : i32",
            f"%outRowOffset{i} = spirv.IMul %outRow{i}, %k256 : i32",
            f"%outIx{i} = spirv.IAdd %outRowOffset{i}, %outCol : i32",
            f"%outAddr{i} = spirv.IAdd %outIx{i}, %k{OUT_FLOAT_BASE} : i32",
            f"%outPtr{i} = spirv.AccessChain %dst[%k0, %outAddr{i}] : {BUF}, i32, i32 -> !spirv.ptr<f32, StorageBuffer>",
            f'spirv.Store "StorageBuffer" %outPtr{i}, %outVal{i} : f32',
        ])
    return "".join("            " + ln + "\n" for ln in lines) + "            spirv.Return\n"


def replace_shader(ir):
    start = ir.index(f"  hal.executable private @{SITE} {{")
    end = ir.index("  hal.executable private @", start + 3)
    block = ir[start:end]
    assert block.count("spirv.func @dbnet_dispatch_83_transpose_256x3840_f32") == 1
    assert "%cst65280_i32 = spirv.Constant 65280" in block and "%cst1244160_i32 = spirv.Constant 1244160" in block
    p = block.index("          spirv.func @")
    block = block[:p]+f"          spirv.GlobalVariable @cs521_Tile : {SHARED}\n"+block[p:]
    lo = block.index("            %cst65536_i32")
    hi = block.index("            spirv.Return\n",lo) + len("            spirv.Return\n")
    return ir[:start] + block[:lo] + shader_body() + block[hi:] + ir[end:]


def validate_indexing():
    # Test every lane, vector component, and physical tile using unique uint32 labels.
    # The array lengths include padding but leave all padding slots unwritten.
    ids = np.arange(ROWS*COLS, dtype=np.int32).reshape(ROWS,COLS)
    result = np.full((COLS,ROWS), -1, dtype=np.int32)
    lanes = np.arange(64)
    src_rows, src_vecs = lanes//4, lanes%4
    for g in range(GROUPS):
        by, bx = divmod(g, COLS//TILE)
        shared = np.full((TILE,PITCH), -1, dtype=np.int32)
        for i in range(4):
            shared[src_rows,4*src_vecs+i] = ids[16*by+src_rows,16*bx+4*src_vecs+i]
        for i in range(4):
            x, y = lanes%16, lanes//16 + 4*i
            result[16*bx+y,16*by+x] = shared[x,y]
        assert (shared[:,16]==-1).all()
    assert np.array_equal(result, ids.T)


def disassemble(module, path):
    with path.open("w") as stream:
        subprocess.run([CP.parent/"iree-dump-module","--output=disassembly",module],check=True,stdout=stream)
    return grids_in_vm(path)


def check_spirv(candidate):
    # Validate the exact bytes carried by the final VMFB using the already installed tool.
    unity = Path("/mnt/c/Program Files/Unity/6000.5.4f1/Editor/Data/PlaybackEngines/AndroidPlayer/NDK/shader-tools/windows-x86_64/spirv-val.exe")
    validator = os.environ.get("SPIRV_VAL") or shutil.which("spirv-val") or str(unity)
    subprocess.run([validator, "--target-env", "vulkan1.2", "-"],input=candidate,check=True)
    words = struct.unpack("<"+"I"*(len(candidate)//4),candidate)
    ops = []
    i=5
    while i<len(words):
        n,op = divmod(words[i],65536)
        assert n>0
        ops.append(op)
        i+=n
    assert i==len(words) and ops.count(224)==1
    return {"target":"vulkan1.2","control_barriers":ops.count(224)}


def build(work,cached,verify_only):
    assert sha(SRC)==SOURCE_SHA and sha(CONTROL)==CONTROL_SHA
    if cached:
        original = cached.read_text()
    else:
        targets = work/"stock.mlir"
        subprocess.run([CP,SRC,*FLAGS,"--compile-to=executable-targets","-o",targets],check=True)
        original,_ = remap(targets.read_text())
    assert hashlib.sha256(original.encode()).hexdigest()==BOUNDED_SHA
    rewritten = work/"transpose.mlir"
    rewritten.write_text(replace_shader(original))
    del original
    module=work/"candidate.vmfb"
    with rewritten.open("rb") as f:
        subprocess.run([CP,"-","--compile-from=executable-targets",FLAGS[0],"-o",module],stdin=f,check=True)
    stock_spv,stock_const = payloads(CONTROL)
    cand_spv,cand_const = payloads(module)
    assert stock_const == cand_const and cand_spv.keys()==stock_spv.keys()
    assert [k for k in cand_spv if cand_spv[k]!=stock_spv[k]]==[KEY]
    spv_validation = check_spirv(cand_spv[KEY])
    control_dispatches=disassemble(CONTROL,work/"stock.dis")
    calls=disassemble(module,work/"cand.dis")
    assert len(calls)==94 and calls==control_dispatches and calls[83]["grid"]==[3840,1,1]
    validate_indexing()
    env={**os.environ,"VK_DRIVER_FILES":"/usr/share/vulkan/icd.d/lvp_icd.json","LP_NUM_THREADS":"4"}
    runner=CP.parent/"iree-run-module"
    info=subprocess.check_output([runner,"--dump_devices=vulkan"],env=env,text=True)
    assert "llvmpipe" in info.lower()
    quality={}
    for title,data,ref in [("frozen",KIT/"input.f32",KIT/"reference.f32"), ("img260",NEXT/"large/input-320.f32",NEXT/"large/reference-320.f32")]:
        for label,which in [("control",CONTROL),("candidate",module)]:
            out=work/(label+".f32")
            subprocess.run([runner,"--device=vulkan","--module="+str(which),"--function=dbnet",
                            "--input=1x3x192x320xf32=@"+str(data),"--output=@"+str(out)],env=env,check=True,capture_output=True)
        a=np.fromfile(work/"candidate.f32","<f4"); expected=np.fromfile(ref,"<f4")
        assert a.size==61440 and np.isfinite(a).all() and np.allclose(a,expected,rtol=1e-4,atol=1e-4)
        assert np.array_equal(a>.30,expected>.30) and sha(work/"control.f32")==sha(work/"candidate.f32")
        quality[title]={"input_sha256":sha(data),"output_sha256":sha(work/"candidate.f32"),
                        "bitwise_equal_to_control":True,"reference_mask_flips":0,"reference_max_abs":float(np.max(abs(a-expected)))}
    rec={"control_sha256":sha(CONTROL),"candidate_sha256":sha(module),"bounded_ir_sha256":BOUNDED_SHA,
         "source_sha256":SOURCE_SHA,"compiler":subprocess.check_output([CP,"--version"],text=True).strip(),
         "changed_shader":KEY,"control_shader_sha256":hashlib.sha256(stock_spv[KEY]).hexdigest(),
         "candidate_shader_sha256":hashlib.sha256(cand_spv[KEY]).hexdigest(),"unchanged_shader_count":len(stock_spv)-1,
         "same_constants":stock_const,"dispatch_count":len(calls),"unchanged_dispatch_grids_and_sizes":True,
         "max_grid_xyz":[max(call["grid"][i] for call in calls) for i in range(3)],
         "max_storage_buffer_range":max(n for call in calls for n in call["binding_sizes"]),
         "input_shape":[ROWS,COLS],"output_shape":[COLS,ROWS],"workgroups":[GROUPS,1,1],"workgroup_size":[64,1,1],
         "tile_shape":[TILE,TILE],"tile_row_pitch":PITCH,"shared_bytes":TILE*PITCH*4,
         "source_byte_range":[IN_VEC_BASE*16,IN_VEC_BASE*16+ROWS*COLS*4],
         "destination_byte_range":[OUT_FLOAT_BASE*4,OUT_FLOAT_BASE*4+ROWS*COLS*4],
         "unchanged_float_payloads_checked":ROWS*COLS,"spirv_validation":spv_validation,"host_checks":quality,
         "physical_timing":"pending"}
    if verify_only:
        assert sha(HERE/"neck.vmfb")==rec["candidate_sha256"] and json.loads((HERE/"manifest.json").read_text())==rec
    else:
        part=HERE/"neck.vmfb.partial"; shutil.copyfile(module,part); part.replace(HERE/"neck.vmfb")
        part=HERE/"manifest.json.partial"; part.write_text(json.dumps(rec,indent=2)+"\n"); part.replace(HERE/"manifest.json")
    print(rec["candidate_sha256"],"checked",file=sys.stderr)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--bounded-ir",type=Path,help="Use the pinned legal320 terminal IR cache.")
    args.add_argument("--verify-only",action="store_true",help="Do not replace the published candidate.")
    ns=args.parse_args()
    with tempfile.TemporaryDirectory(prefix="cs521-transpose-") as tmp:
        build(Path(tmp),ns.bounded_ir,ns.verify_only)

