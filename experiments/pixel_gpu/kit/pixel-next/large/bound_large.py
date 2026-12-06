"""Bound both large grids, audit actual VM dispatches, then publish only validated artifacts."""
import argparse,collections,hashlib,json,os,re,shutil,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import build_large as b
from legalize_grid import remap,grids_in_vm,LIMIT

def make(work,mode):
    name=mode+'-large'
    source=work/(name+'.mlir')
    orig=work/(mode+'-targets.mlir')
    b.execute([b.TOOLS/'iree-compile',source,'--compile-from=global-optimization','--compile-to=executable-targets',*b.FLAGS,'-o',orig])
    rendered,changes=remap(orig.read_text())
    bounded=work/(mode+'-bounded.mlir');bounded.write_text(rendered)
    dump=work/(mode+'-bounded-spv')
    module=work/(mode+'-bounded.vmfb')
    b.execute([b.TOOLS/'iree-compile',bounded,'--compile-from=executable-targets',*b.FLAGS,'--iree-hal-dump-executable-binaries-to='+str(dump),'-o',module])
    dis=work/(mode+'-bounded-vm.txt')
    old=work/(mode+'-large.vmfb')
    oldvm=work/(mode+'-prior-vm.txt')
    for mod,txt in [(module,dis),(old,oldvm)]:
        with txt.open('wb') as f:subprocess.run([b.TOOLS/'iree-dump-module','--output=disassembly',mod],stdout=f,check=True)
    actual=grids_in_vm(dis);prior=grids_in_vm(oldvm)
    assert all(all(0<x<=LIMIT for x in d['grid']) for d in actual)
    assert len(actual)==len(prior)
    changed=0
    for a,p in zip(actual,prior):
        assert np.prod(a['grid'])==np.prod(p['grid']) and a['binding_sizes']==p['binding_sizes']
        if a['grid']!=p['grid']:assert max(p['grid'])>LIMIT;changed+=1
    assert changed>=len(changes)
    largest=[max(d['grid'][i] for d in actual) for i in range(3)]
    maxbind=max(n for d in actual for n in d['binding_sizes'])
    allocation_sizes=[]
    constants={}
    for line in dis.open():
        if line.startswith('vm.func '): constants.clear()
        assignment=re.match(r'\s*(%i\d+)(?::\d+)? = (.*)',line)
        if assignment:
            key,rhs=assignment.groups();constants.pop(key,None)
            c=re.match(r'vm.const.i(?:32|64)(?:\.zero|( (-?\d+)))',rhs)
            if c:constants[key]=int(c[2] or 0)
        alloc=re.search(r'vm.call @hal\.(device\.queue\.alloca|allocator\.allocate)\(([^)]+)\)',line)
        if alloc:
            args=alloc[2].split(', ')
            allocation_sizes.append(constants[args[7] if alloc[1]=='device.queue.alloca' else args[-1]])
    # The two selected math shaders are intentionally untouched by the grid fixes.
    target_spvs=sorted(dump.glob('*matmul_15360x64x2304_f*.spv'))
    assert len(target_spvs)==2
    math=[]
    for p in target_spvs:
        original=work/(name+'-spv')/p.name
        assert b.sha(original)==b.sha(p),(original,p)
        math.append(dict(shader=p.name,sha256=b.sha(p),numeric=b.spv_types(p)))
    result,raw=b.check_runtime(work,mode+'-bounded',module,mode)
    first=work/(name+'.out')
    assert raw.read_bytes()==first.read_bytes(),'Expected exactly equivalent output after virtual grid remapping'
    record=dict(sha256=b.sha(module),bounded_ir_sha256=b.sha(bounded),unbounded_sha256=b.sha(old),changed_exports=changes,changed_dispatches=changed,total_dispatches=len(actual),max_grid_xyz=largest,max_descriptor_binding_bytes=maxbind,max_single_allocation_bytes=max(allocation_sizes),physical_execution='pending',software_exact='bitwise-identical to same module before grid repair',host_check=result,verified_target_shaders=math)
    print(name,json.dumps({k:record[k] for k in ['sha256','changed_dispatches','total_dispatches','max_grid_xyz','max_descriptor_binding_bytes']}),flush=True)
    return module,raw,record
def main(work):
    with ThreadPoolExecutor(2) as pool:
        variants=list(pool.map(lambda m:make(work,m),('stock','packed')))
    manifest=json.loads((work/'unbounded-verification.json').read_text())
    manifest['grid_legalization']={}
    for mode,(mod,raw,rec) in zip(('stock','packed'),variants):
        name=mode+'-large';manifest['grid_legalization'][name]=rec
        manifest['modules'][name]['unbounded_module_sha256']=manifest['modules'][name]['module_sha256']
        manifest['modules'][name]['module_sha256']=rec['sha256']
        manifest['host'][name]=dict(rec['host_check'],target='Exact grid-compliant Android VMFB')
        manifest['modules'][name].update({k:rec[k] for k in ['changed_dispatches','total_dispatches','max_grid_xyz','max_descriptor_binding_bytes','max_single_allocation_bytes','bounded_ir_sha256']})
    # The small oracle is also a HOST output of the exact historical module.
    env=dict(os.environ,VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/lvp_icd.json',LP_NUM_THREADS='4')
    sm=b.GPU/'pixel-fp16/storage/packed-both.vmfb';small=work/'packed-320-host.f32'
    b.execute([b.TOOLS/'iree-run-module','--device=vulkan','--module='+str(sm),'--function=dbnet','--input=1x3x192x320xf32=@'+str(b.OUT/'input-320.f32'),'--output=@'+str(small)],env=env)
    old_small=(work/'physical-packed-320.f32').read_bytes()
    small_stats=b.diff(np.fromfile(small,dtype='<f4'),np.frombuffer(old_small,dtype='<f4'))
    assert small_stats['outside_1e4']==small_stats['mask_flips']==0
    manifest['historical_small']['packed']['historical_pixel_sha256']=hashlib.sha256(old_small).hexdigest()
    manifest['historical_small']['packed'].update(candidate_reference_source='Mesa lavapipe host output of exact 320 packed Android module',candidate_reference_sha256=b.sha(small),host_vs_prior_physical=small_stats)
    manifest['candidate_reference_source']='Mesa lavapipe host output of exact 640 grid-compliant packed Android VMFB'
    manifest['candidate_reference_sha256']=b.sha(variants[1][1])
    manifest['grid_requirement']='Physical Pixel maxStorageBufferRange must cover max_descriptor_binding_bytes. Previously captured JSON did not retain the limit. Check live driver before any 640 dispatch.'
    for mode,(mod,raw,rec) in zip(('stock','packed'),variants):
        dest=b.OUT/(mode+'-large.vmfb');shutil.copyfile(mod,dest.with_suffix('.partial'));dest.with_suffix('.partial').replace(dest)
    shutil.copyfile(variants[1][1],b.OUT/'candidate-reference.f32')
    shutil.copyfile(small,b.OUT/'candidate-reference-320.f32')
    (b.OUT/'verification.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (b.OUT/'modules.json').write_text(json.dumps(manifest['modules'],indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scratch',type=Path);main(p.parse_args().scratch)
