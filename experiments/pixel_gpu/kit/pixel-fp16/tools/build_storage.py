import argparse, hashlib, json, re, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

p = Path(sys.argv[1])
kit = Path("/mnt/c/Users/zuhai/Downloads/CS521-DBNet-GPU/pixel-fp16")
out = kit / "storage"
out.mkdir(exist_ok=True, parents=True)
compile = Path.home() / "workspaces/cs521-scene-text/.venv/bin/iree-compile"
source = (p / "global.mlir").read_text()
old = 'compute = fp32|int32, storage = b32,'
new = 'compute = fp16|fp32|int32, storage = b16|b32,'
assert source.count(old)==1
def h(path):
    with path.open('rb') as f: return hashlib.file_digest(f,"sha256").hexdigest()
def build(label):
    text = source.replace(old,new)
    selectors = {"neck68":"%217", "head86":"%250", "head89":"%260"}
    keys = list(selectors)[:2] if label=="both" else ([label] if label in selectors else [])
    for name in keys:
        mark = selectors[name]
        rx = re.compile(r"^(    "+mark+r" = linalg.matmul ins\()(%[\w]+), (%[\w]+) : (tensor<\d+x\d+xf32>), (tensor<\d+x\d+xf32>)(\) outs\(.*)$",re.M)
        m, = rx.finditer(text)
        first, A, B, TA, TB, end = m.groups()
        pre=[]
        for operand, typ, var in ((A,TA,"lhs"),(B,TB,"rhs")):
            ftyp=typ.replace("xf32>","xf16>")
            tag="%"+name+var
            pre += [f"    {tag}empty = tensor.empty() : {ftyp}", f'    {tag} = linalg.generic {{indexing_maps = [affine_map<(d0,d1)->(d0,d1)>, affine_map<(d0,d1)->(d0,d1)>], iterator_types = ["parallel", "parallel"]}} ins({operand} : {typ}) outs({tag}empty : {ftyp}) {{', "    ^bb0(%x: f32, %unused: f16):", "      %rounded = arith.truncf %x : f32 to f16", "      linalg.yield %rounded : f16", "    } -> " + ftyp]
        pre.append(first + "%"+name+"lhs, %"+name+"rhs : "+TA.replace("xf32>","xf16>")+", "+TB.replace("xf32>","xf16>")+end)
        text=text[:m.start()]+"\n".join(pre)+text[m.end():]
    variant="packed-"+label
    intermediate=p/(variant+".mlir")
    intermediate.write_text(text)
    dump=p/(variant+"-spv")
    dumpsrc=p/(variant+"-sources")
    executable=out/(variant+".vmfb")
    argv=[str(compile), str(intermediate), "--compile-from=global-optimization", "--iree-hal-target-backends=vulkan-spirv", "--iree-global-opt-use-im2col-for-convs", "--iree-hal-dump-executable-binaries-to="+str(dump), "--iree-hal-dump-executable-sources-to="+str(dumpsrc), "-o",str(executable)]
    proc=subprocess.run(argv,capture_output=True)
    (p/(variant+".log")).write_bytes(proc.stderr)
    if proc.returncode:
        print(variant,"FAILED",proc.stderr[:600],flush=True);return False
    record={"precision_sites":keys,"flags":argv[2:-2],"compiler":subprocess.check_output([compile,"--version"],text=True),"global_graph_sha":h(p/"global.mlir"),"rewritten_global_graph_sha":h(intermediate),"module_sha256":h(executable),"shaders":{f.name:h(f) for f in sorted(dump.glob("*.spv"))}}
    (out/(variant+".json")).write_text(json.dumps(record,indent=2))
    print(variant,record["module_sha256"],len(record["shaders"]),flush=True)
    return True
with ThreadPoolExecutor(max_workers=2) as pool:
    ok=list(pool.map(build,sys.argv[2:]))
sys.exit(not all(ok))
