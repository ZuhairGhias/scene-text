"""Regenerate the three FP32 Pixel schedules and verify their compiled artifacts (WSL)."""
import hashlib
import json
import os
import re
import struct
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent
KIT = OUT.parent.parent
COMPILER = Path(os.environ.get("IREE_COMPILE", str(Path.home()/"workspaces/cs521-scene-text/.venv/bin/iree-compile")))
BASE_MANIFEST = json.loads((KIT/"pixel-baselines/stock-im2col.json").read_text())
SOURCE = Path(os.environ.get("DBNET_FIXTURE_MLIR",BASE_MANIFEST["source_recipe"]))
SITES = (52,55,58)
OLD = "tile_sizes = [[12, 256], [6, 8], [0, 0, 4]]"
NEW = "tile_sizes = [[12, 128], [6, 4], [0, 0, 4]]"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def run(*args):
    subprocess.run(list(map(str,args)),check=True)

def extract_spirv(flatbuffer):
    def val(fmt,address):
        return struct.unpack_from(fmt,flatbuffer,address)[0]
    def ref(address):
        return address+val("<I",address)
    def field(table,i):
        vtable=table-val("<i",table)
        assert 4+2*i<val("<H",vtable)
        slot=val("<H",vtable+4+2*i)
        assert slot
        return table+slot
    assert flatbuffer[:4]==flatbuffer[68:72]==b"VKE1"
    modules=ref(field(ref(64),3))
    assert val("<I",modules)==1
    vector=ref(field(ref(modules+4),0))
    code=flatbuffer[vector+4:vector+4+4*val("<I",vector)]
    assert code[:4]==bytes.fromhex("03022307")
    return code

def payloads(module):
    with zipfile.ZipFile(module) as z:
        return ({name:extract_spirv(z.read(name)) for name in z.namelist() if name.endswith("_vulkan_spirv_fb.fb")},
                {name:sha(z.read(name)) for name in z.namelist() if name!="module.fb" and not name.endswith("_vulkan_spirv_fb.fb")})

def host_launches(hal):
    result=[]
    with hal.open() as src:
        for line in src:
            if "hal.command_buffer.dispatch<" in line:
                match=re.search(r"_executable_\d+_(\w+) : !hal.executable\).*?workgroups\(\[([^\]]+)\]\)",line)
                assert match,line[:180]
                name=match[1]
                counts=[int(word.strip().removeprefix("%c")) for word in match[2].split(",")]
                result.append((name,counts))
    return result

def operations(binary):
    words=struct.unpack(f"<{len(binary)//4}I",binary)
    index,stats=5,Counter()
    float_types,vec_types={},{}
    local_size=None
    while index<len(words):
        count,op=divmod(words[index],65536)
        assert count>0
        args=words[index+1:index+count]
        if op==16 and args[1]==17:
            local_size=list(args[2:])
        elif op==22:float_types[args[0]]=args[1]
        elif op==23:vec_types[args[0]]=(args[1],args[2])
        elif op==12 and args[3]==50: # GLSL.std.450 Fma in the emitted shaders
            ty=args[0]
            if ty in vec_types:
                et,lanes=vec_types[ty]
                stats[f"fma_v{lanes}f{float_types[et]}"]+=1
        elif op==224:stats["workgroup_or_subgroup_barrier"]+=1
        index+=count
    assert local_size==[32,2,1] and set(float_types.values())=={32}
    return dict(local_size=local_size,static_loop_body_instructions=dict(stats),declared_float_widths=[32])

def main():
    tmp=Path(tempfile.mkdtemp(prefix="cs521-stage4-fp32-"))
    flags=BASE_MANIFEST["flags"]
    assert sha(SOURCE.read_bytes())==BASE_MANIFEST["source_sha256"]
    baseline=KIT/"pixel-baselines/stock-im2col.vmfb"
    assert sha(baseline.read_bytes())==BASE_MANIFEST["module_sha256"]
    out=OUT/"stage4-tiles.vmfb"
    config_dir=tmp/"configs"
    stock_hal=tmp/"stock-hal.mlir"
    candidate_hal=tmp/"candidate-hal.mlir"
    run(COMPILER,SOURCE,*flags,"--compile-to=hal",f"--iree-hal-dump-executable-configurations-to={config_dir}","-o",stock_hal)
    overrides=[]
    for site in SITES:
        cfg=config_dir/f"configured_module_dbnet_dispatch_{site}.mlir"
        text=cfg.read_text()
        assert text.count(OLD)==1 and text.count(f"func.func @dbnet_dispatch_{site}_matmul_60x512x4608_f32")==1
        replacement=tmp/f"site-{site}.mlir"
        replacement.write_text(text.replace(OLD,NEW))
        overrides.append(f"--iree-hal-substitute-executable-configuration=dbnet_dispatch_{site}={replacement}")
    run(COMPILER,SOURCE,*flags,*overrides,"--compile-to=hal","-o",candidate_hal)
    run(COMPILER,candidate_hal,"--compile-from=hal","--iree-hal-target-backends=vulkan-spirv","-o",out)
    base_calls=host_launches(stock_hal)
    new_calls=host_launches(candidate_hal)
    assert len(base_calls)==len(new_calls)
    grid_diff={}
    for (sn,sizes),(cn,new_sizes) in zip(base_calls,new_calls):
        assert sn==cn
        if sizes!=new_sizes:
            assert sizes==[10,1,1] and new_sizes==[20,1,1]
            grid_diff[sn]={"before":sizes,"after":new_sizes}
    expected={f"dbnet_dispatch_{s}" for s in SITES}
    assert set(grid_diff)==expected
    base,params0=payloads(baseline)
    new,params1=payloads(out)
    assert params0==params1 and set(base)==set(new)
    changed={key.removesuffix("_vulkan_spirv_fb.fb") for key in base if base[key]!=new[key]}
    assert changed==expected
    shaders={}
    for name in sorted(changed):
        key=name+"_vulkan_spirv_fb.fb"
        shaders[name]=dict(control_sha256=sha(base[key]),candidate_sha256=sha(new[key]),control=operations(base[key]),candidate=operations(new[key]))
    manifest=dict(model=out.name,sha256=sha(out.read_bytes()),compiler=BASE_MANIFEST["compiler"],source_sha256=BASE_MANIFEST["source_sha256"],control="../.."+"/pixel-baselines/stock-im2col.vmfb",control_sha256=BASE_MANIFEST["module_sha256"],stock_flags=flags,operation="FP32 GEMM with M=60, N=512, K=4608",schedule_before=OLD,schedule_after=NEW,grid_diff=grid_diff,launch_count_including_initializers=len(base_calls),unchanged_shaders=len(base)-len(changed),unchanged_parameters=params0,spirv=shaders,workspace=str(tmp))
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({key:manifest[key] for key in ("model","sha256","grid_diff","unchanged_shaders","workspace")}))
if __name__=="__main__":
    main()
