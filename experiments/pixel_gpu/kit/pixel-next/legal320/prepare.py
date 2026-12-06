"""Prepare the four 320px models' unmodified IREE executable-targets and staged numerical controls."""
import argparse, hashlib, json, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
KIT=HERE.parents[1]
CP=Path.home()/'workspaces/cs521-scene-text/.venv/bin/iree-compile'
SRC=Path.home()/'workspaces/cs521-dbnet-cpu-traces/artifacts/cpu_dispatch/fixture/android-knob0.mlir'
FLAGS=['--iree-hal-target-backends=vulkan-spirv','--iree-global-opt-use-im2col-for-convs']
MODELS={'stock':KIT/'pixel-baselines/stock-im2col.vmfb','head':KIT/'pixel-next/head/head-phase.vmfb','stage4':KIT/'pixel-next/stage4/stage4-tiles.vmfb','packed':KIT/'pixel-fp16/storage/packed-both.vmfb'}
def sha(p):
    with p.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def run(*args):
    subprocess.run([str(x) for x in args],check=True,stdout=subprocess.DEVNULL)
def precision(text):
    cap='compute = fp32|int32, storage = b32,'
    assert text.count(cap)==1
    text=text.replace(cap,'compute = fp16|fp32|int32, storage = b16|b32,')
    for selector,site in [('%217','neck68'),('%250','head86')]:
        rx=re.compile(r'^(    '+selector+r' = linalg.matmul ins\()(%\w+), (%\w+) : (tensor<3840x2304xf32>), (tensor<2304x64xf32>)(\) outs\(.*)$',re.M)
        m,=rx.finditer(text);prefix,a,b,ta,tb,end=m.groups(); lines=[]
        for operand,typ,short in [(a,ta,'lhs'),(b,tb,'rhs')]:
            ft=typ.replace('xf32>','xf16>');tag='%'+site+short
            lines += [f'    {tag}empty = tensor.empty() : {ft}',f'    {tag} = linalg.generic {{indexing_maps = [affine_map<(d0,d1)->(d0,d1)>, affine_map<(d0,d1)->(d0,d1)>], iterator_types = ["parallel", "parallel"]}} ins({operand} : {typ}) outs({tag}empty : {ft}) {{','    ^bb0(%x: f32, %unused: f16):','      %rounded = arith.truncf %x : f32 to f16','      linalg.yield %rounded : f16','    } -> '+ft]
        lines.append(prefix+'%'+site+'lhs, %'+site+'rhs : '+ta.replace('xf32>','xf16>')+', '+tb.replace('xf32>','xf16>')+end)
        text=text[:m.start()]+'\n'.join(lines)+text[m.end():]
    return text
def prepare(work):
    work.mkdir(exist_ok=True,parents=True)
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(KIT/'pixel-next/head'))
    from phase_conv import rewrite
    assert sha(SRC)=='14b5aa24ab4d3a4bf5bfac9bc133ac3f549e8d6e80d5f43aa37a1beeb3050627'
    def build(name):
        source=SRC; flags=list(FLAGS)
        if name=='head':
            source=work/'head.mlir';rewrite(SRC,source)
            assert sha(source)==json.loads((KIT/'pixel-next/head/manifest.json').read_text())['phase_source_sha256']
        elif name=='packed':
            spec=json.loads((KIT/'pixel-fp16/storage/packed-both.json').read_text())
            g=work/'global.mlir';run(CP,SRC,*FLAGS,'--compile-to=global-optimization','-o',g)
            assert sha(g)==spec['global_graph_sha']
            source=work/'packed.mlir';source.write_text(precision(g.read_text()))
            assert sha(source)==spec['rewritten_global_graph_sha']
            flags=['--compile-from=global-optimization',*FLAGS]
        elif name=='stage4':
            configs=work/'cfg'; h=work/'stage4-config.mlir'
            run(CP,SRC,*FLAGS,'--compile-to=hal','--iree-hal-dump-executable-configurations-to='+str(configs),'-o',h)
            meta=json.loads((KIT/'pixel-next/stage4/manifest.json').read_text()); before=meta['schedule_before'];after=meta['schedule_after']
            for n in (52,55,58):
                s=(configs/f'configured_module_dbnet_dispatch_{n}.mlir').read_text();assert s.count(before)==1
                alt=work/f'cfg-{n}.mlir';alt.write_text(s.replace(before,after));flags.append(f'--iree-hal-substitute-executable-configuration=dbnet_dispatch_{n}='+str(alt))
        target=work/f'{name}-targets.mlir'
        run(CP,source,*flags,'--compile-to=executable-targets','-o',target)
        print('target',name,target,flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(build,MODELS))
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('work',type=Path);prepare(arg.parse_args().work.resolve())
