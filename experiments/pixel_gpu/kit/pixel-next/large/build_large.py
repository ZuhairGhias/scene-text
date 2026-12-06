"""Build and verify the two large Android Vulkan DBNet modules; invoke after prepare_large.py."""
import argparse,collections,hashlib,json,os,re,shutil,struct,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
GPU=OUT.parents[1]
CS=Path.home()/'workspaces/cs521-scene-text'
TOOLS=CS/'.venv/bin'
OLD=CS.parent/'cs521-dbnet-cpu-traces/artifacts/cpu_dispatch/fixture/android-knob0.mlir'
FLAGS=['--iree-hal-target-backends=vulkan-spirv','--iree-global-opt-use-im2col-for-convs']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def execute(cmd,env=None):
    res=subprocess.run(list(map(str,cmd)),capture_output=True,env=env)
    if res.returncode:raise RuntimeError(f'command {cmd[:3]} failed: {res.stderr.decode(errors="replace")[-1500:]}')
    return res
def gopt(src,dest):
    execute([TOOLS/'iree-compile',src,*FLAGS,'--compile-to=global-optimization','-o',dest])
    s=dest.read_text()
    if s.startswith('module @jit_full attributes'):
        dest.write_text(s.replace('module @jit_full attributes','module @module attributes',1))
def rewrite(s):
    cap='compute = fp32|int32, storage = b32,'
    assert s.count(cap)==1
    s=s.replace(cap,'compute = fp16|fp32|int32, storage = b16|b32,')
    rx=re.compile(r'^(    (%\w+) = linalg.matmul ins\()(%\w+), (%\w+) : (tensor<15360x2304xf32>), (tensor<2304x64xf32>)(\) outs\(.*)$',re.M)
    matches=list(rx.finditer(s))
    assert len(matches)==2 and [m[2] for m in matches]==['%217','%250']
    for m,name in reversed(list(zip(matches,['neck68','head86']))):
        lhs,rhs,lt,rt=m[3],m[4],m[5],m[6]
        added=[]
        for op,typ,short in [(lhs,lt,'lhs'),(rhs,rt,'rhs')]:
            ftyp=typ.replace('xf32>','xf16>'); out='%'+name+short
            added.extend([f'    {out}empty = tensor.empty() : {ftyp}',f'    {out} = linalg.generic {{indexing_maps = [affine_map<(d0,d1)->(d0,d1)>, affine_map<(d0,d1)->(d0,d1)>], iterator_types = ["parallel", "parallel"]}} ins({op} : {typ}) outs({out}empty : {ftyp}) {{','    ^bb0(%x: f32, %unused: f16):','      %rounded = arith.truncf %x : f32 to f16','      linalg.yield %rounded : f16','    } -> '+ftyp])
        added.append(m[1]+'%'+name+'lhs, %'+name+'rhs : '+lt.replace('xf32>','xf16>')+', '+rt.replace('xf32>','xf16>')+m[7])
        s=s[:m.start()]+'\n'.join(added)+s[m.end():]
    return s
def spv_types(p):
    w=struct.unpack('<'+'I'*(p.stat().st_size//4),p.read_bytes()); assert w[0]==0x07230203
    i=5;floats={};vectors={};types={};ins=[]
    while i<len(w):
        wc,op=w[i]>>16,w[i]&65535; assert wc
        v=w[i+1:i+wc];ins.append((op,v))
        if op==22:floats[v[0]]=v[1]
        if op==23:vectors[v[0]]=v[1]
        if op in [61,65,79,80,81,82,83,86,115,124,129,133,12,245]:types[v[1]]=v[0]
        i+=wc
    def width(t):return floats.get(vectors.get(t,t))
    conv=collections.Counter()
    fm=collections.Counter()
    for op,v in ins:
        if op==115:conv[(width(types.get(v[2])),width(v[0]))]+=1
        if op in (129,133) or (op==12 and len(v)>=4 and v[3]==50):fm[width(v[0])]+=1
    return {'conversions':{str(k):v for k,v in conv.items()},'float_add_mul_fma_widths':{str(k):v for k,v in fm.items()},'cooperative_matrix_ops':sum(o in (4456,4457,4458,4459,4460) for o,v in ins)}
def compile_variant(work,name,text,android=True):
    src=work/(name+'.mlir');src.write_text(text)
    dst=work/(name+'.vmfb')
    dump=work/(name+'-spv');mlir=work/(name+'-sources')
    execute([TOOLS/'iree-compile',src,'--compile-from=global-optimization',*FLAGS,'--iree-hal-dump-executable-binaries-to='+str(dump),'--iree-hal-dump-executable-sources-to='+str(mlir),'-o',dst])
    files=sorted(dump.glob('*matmul_15360x64x2304_f*.spv'))
    assert len(files)==2, [p.name for p in files]
    sources=sorted(mlir.glob('*.mlir'))
    kernels=[]
    for p in files:
        i=int(re.search('dispatch_(\\d+)',p.name)[1])
        srcfile=next(k for k in sources if k.name.endswith(f'dispatch_{i}.mlir'))
        info=spv_types(p)
        line,=[line.strip() for line in srcfile.read_text().splitlines() if ' = linalg.matmul ins(' in line]
        is_packed='packed' in name
        if is_packed:
            assert 'tensor<15360x2304xf16>, tensor<2304x64xf16>' in line and 'tensor<15360x64xf32>' in line
            assert info['conversions'].get('(16, 32)',0)>0 and '16' not in info['float_add_mul_fma_widths']
            assert info['cooperative_matrix_ops']==0
        else:
            assert 'tensor<15360x2304xf32>, tensor<2304x64xf32>' in line and 'tensor<15360x64xf32>' in line
        assert '32' in info['float_add_mul_fma_widths']
        if android:shutil.copyfile(srcfile,OUT/(name+f'-dispatch-{i}.mlir'))
        kernels.append({'dispatch':i,'spirv':p.name,'spirv_sha256':sha(p),'matmul':line,**info})
    record={'module_sha256':sha(dst),'compiled_graph_sha256':sha(src),'kernels':kernels,'shader_count':len(list(dump.glob('*.spv')))}
    print('compiled',name,[(x['dispatch'],x['spirv']) for x in kernels],flush=True)
    return dst,record
def diff(x,y):
    assert x.shape==y.shape and x.dtype==y.dtype==np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
    delta=np.abs(x-y)
    return dict(max_abs=float(delta.max()),mean_abs=float(delta.mean()),outside_1e4=int((delta>(1e-4+1e-4*np.abs(y))).sum()),mask_flips=int(((x>.3)!=(y>.3)).sum()),pixels=x.size)
def check_runtime(work,key,module,precision):
    env=dict(os.environ,VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/lvp_icd.json',LP_NUM_THREADS='4')
    p=work/(key+'.out')
    exe=[TOOLS/'iree-run-module','--device=vulkan','--module='+str(module),'--function=dbnet','--input=1x3x384x640xf32=@'+str(OUT/'input.f32'),'--output=@'+str(p)]
    execute(exe,env=env)
    x=np.fromfile(p,dtype='<f4'); y=np.fromfile(OUT/'reference.f32',dtype='<f4');z=np.fromfile(work/'pytorch-mixed.f32',dtype='<f4')
    assert x.shape==(384*640,)
    result={'host_software':'Mesa lavapipe Vulkan','tested_module_sha256':sha(module),'output_sha256':sha(p),'vs_pytorch_fp32':diff(x,y),'vs_pytorch_mixed':diff(x,z)}
    if result['vs_pytorch_fp32' if precision=='stock' else 'vs_pytorch_mixed']['outside_1e4']>0:
        raise ValueError(str(result))
    return result,p
def historical_small_check(work):
    import tarfile
    root=GPU/'pixel-fp16/quality/results'
    manifest=json.loads((CS/'results/icdar2015_validation/dataset_manifest.json').read_text())
    ident=json.loads((OUT/'fixture.json').read_text())['image_id']
    index,=[i for i,row in enumerate(manifest) if row['id']==ident]
    info={}
    for label,folder,ref in [('stock','stock-im2col-flush',OUT/'reference-320.f32'),('packed','packed-both-flush',work/'pytorch-mixed-320.f32')]:
        archives=sorted((root/folder).glob('outputs-500-*.tar'))
        candidates=[]
        for archive in archives:
            receipt=json.loads(archive.with_suffix('.json').read_text())
            if receipt['runner_sha256']==sha(GPU/'pixel-fp16/quality/quality-runner-flush'):
                candidates.append((archive,receipt))
        assert candidates
        archive,receipt=candidates[-1]
        with tarfile.open(archive) as tar:raw=tar.extractfile(f'{index:04}.out').read()
        metric=diff(np.frombuffer(raw,dtype='<f4'),np.fromfile(ref,dtype='<f4'))
        assert metric['outside_1e4']==metric['mask_flips']==0
        info[label]={'actual_pixel_image':ident,'physical_module_sha256':receipt['module_sha256'],'historical_archive':str(archive),'actual_vs_independent_pytorch':metric}
        if label=='packed':
            f=work/'physical-packed-320.f32';f.write_bytes(raw)
            info[label]['candidate_reference_source']='previous physical Pixel packed run, same img_260 / identical bytes'; info[label]['candidate_reference_sha256']=sha(f)
    return info

def build(work):
    for file,out in [(work/'stock-320.mlir','global-320.mlir'),(work/'stock.mlir','global.mlir'),(OLD,'historical-global.mlir')]:
        gopt(file,work/out)
    assert sha(work/'historical-global.mlir')==sha(work/'global-320.mlir')
    base=(work/'global.mlir').read_text();mixed=rewrite(base)
    ver=execute([TOOLS/'iree-compile','--version']).stdout.decode().strip()
    out={'compiler':ver,'flags':FLAGS,'global_320_reexport_sha256':sha(work/'global-320.mlir'),'global_320_original_sha256':sha(work/'historical-global.mlir'),'fixture':json.loads((OUT/'fixture.json').read_text()),'targets':['neck.smooth_convs.0.conv','det_head.binarize.0'],'modules':{},'host':{}}
    items=[('stock-large',base),('packed-large',mixed)]
    with ThreadPoolExecutor(2) as pool:
        built=list(pool.map(lambda x:compile_variant(work,*x),items))
    for (n,t),(mod,rec) in zip(items,built):
        out['modules'][n]=rec
    (work/'unbounded-modules.json').write_text(json.dumps(out,indent=2)+'\n')
    rawpaths={}
    for (n,t),(mod,rec) in zip(items,built):
        mode=n.split('-')[0]
        try:
            r,raw=check_runtime(work,n,mod,mode)
            r['target']='Exact Android VMFB'
        except (RuntimeError,ValueError) as e:
            out['host'][n+'-exact-error']=str(e)[:1000]
            old='subgroup_size_choices = [64]';assert t.count(old)==1
            alt,altrec=compile_variant(work,n+'-lavapipe',t.replace(old,'subgroup_size_choices = [8]'),android=False)
            r,raw=check_runtime(work,n+'-lavapipe',alt,mode)
            r['target']='Same graph targeted to lavapipe subgroup size 8'; r['host_module']=altrec
        rawpaths[mode]=raw;out['host'][n]=r
    compare=diff(np.fromfile(rawpaths['packed'],dtype='<f4'),np.fromfile(rawpaths['stock'],dtype='<f4'))
    shutil.copyfile(rawpaths['packed'],work/'unbounded-candidate.f32')
    shutil.copyfile(work/'pytorch-mixed.f32',OUT/'pytorch-mixed-reference.f32')
    shutil.copyfile(work/'pytorch-mixed-320.f32',OUT/'pytorch-mixed-reference-320.f32')
    out['host']['packed_vs_stock_same_sw_device']=compare
    out['historical_small']=historical_small_check(work)
    out['candidate_reference_source']=out['host']['packed-large']['target'];out['candidate_reference_sha256']=sha(work/'unbounded-candidate.f32')
    (work/'unbounded-verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out['host']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scratch',type=Path);build(p.parse_args().scratch)
