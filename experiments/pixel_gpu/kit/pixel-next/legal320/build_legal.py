"""Build legal 2D grids and check all linked launches, unchanged shaders, and fixture outputs."""
import argparse, collections, json, os, re, sys, subprocess, tempfile, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.dont_write_bytecode=True
from prepare import HERE, KIT, CP, MODELS, sha, run, prepare
sys.path.insert(0,str(KIT/'pixel-next/large'))
from legalize_grid import remap, grids_in_vm, LIMIT
sys.path.insert(0,str(KIT/'pixel-next/stage4'))
from build_stage4 import payloads
def write(f,data):
    p=f.with_suffix(f.suffix+'.part');p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');p.replace(f)
def main(work):
    work.mkdir(exist_ok=True,parents=True)
    if not all((work/(n+'-targets.mlir')).is_file() for n in MODELS):prepare(work)
    bin=CP.parent
    def grids(mod,f):
        with f.open('w') as stream:subprocess.run([bin/'iree-dump-module','--output=disassembly',mod],check=True,stdout=stream)
        return grids_in_vm(f)
    def build(name):
        baseline=MODELS[name]; target=work/(name+'-targets.mlir')
        new,edits=remap(target.read_text()); bounded=work/(name+'-bounded.mlir');bounded.write_text(new);del new
        model=work/(name+'-legal.vmfb');run(CP,bounded,'--compile-from=executable-targets','--iree-hal-target-backends=vulkan-spirv','-o',model)
        before=grids(baseline,work/(name+'-before.dis'));after=grids(model,work/(name+'-after.dis'))
        changed=[]; assert len(before)==len(after)
        mapping={tuple(e['original']):e['physical'] for e in edits}
        for i,(a,b) in enumerate(zip(before,after)):
            assert a['binding_sizes']==b['binding_sizes'],(name,i)
            if a['grid']!=b['grid']:
                assert max(a['grid'])>LIMIT and b['grid']==mapping[tuple(a['grid'])],(name,i,a,b)
                assert np.prod(a['grid'])==np.prod(b['grid'])
                changed.append({'launch':i,'old':a['grid'],'new':b['grid']})
            assert min(b['grid'])>0 and max(b['grid'])<=LIMIT,(name,i,b)
        assert changed
        old_params,old_constants=payloads(baseline);new_params,new_constants=payloads(model)
        assert old_constants==new_constants and set(old_params)==set(new_params),(name,'constants/shader groups')
        changed_names=sorted(k for k in old_params if old_params[k]!=new_params[k])
        expected=sorted(re.match(r'((?:dbnet|_initializer_\d+)_dispatch_\d+)_',e['export'])[1]+'_vulkan_spirv_fb.fb' for e in edits)
        assert changed_names==expected,(name,changed_names,expected)
        mod=HERE/(name+'.vmfb')
        if mod.exists():assert sha(mod)==sha(model)
        else:shutil.copyfile(model,mod)
        rec={'model':name,'old_vmfb_sha256':sha(baseline),'legal_vmfb_sha256':sha(mod),'edits':edits,'total_launches_including_initializers':len(after),'changed_launches':changed,'max_new_grid_per_axis':[max(r['grid'][dim] for r in after) for dim in range(3)],'all_launches_within_portable_limit':True,'portable_limit':LIMIT,'unchanged_shader_count':len(old_params)-len(changed_names),'changed_shader_exports':changed_names,'other_archive_digests':old_constants,'final_disassembly_sha256':sha(work/(name+'-after.dis')),'all_final_grids':[r['grid'] for r in after]}
        write(HERE/(name+'-grids.json'),rec)
        print('READY',name,rec['legal_vmfb_sha256'],len(after),changed,flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(build,MODELS))
    driver='/usr/share/vulkan/icd.d/lvp_icd.json'
    env={**os.environ,'VK_DRIVER_FILES':driver,'VK_ICD_FILENAMES':driver}
    detail=subprocess.check_output([bin/'iree-run-module','--dump_devices=vulkan'],env=env,text=True)
    assert 'llvmpipe' in detail.lower()
    def check(name):
        imgs=[('frozen',KIT/'input.f32',KIT/'reference.f32')]
        if name in ('stock','packed'):
            imgs += [('size320',KIT/'pixel-next/large/input-320.f32',KIT/'pixel-next/large'/('reference-320.f32' if name=='stock' else 'pytorch-mixed-reference-320.f32'))]
        rec={}
        for tag,inp,ref in imgs:
            vals={}; hashes={}
            for label,model in [('old',MODELS[name]),('new',HERE/(name+'.vmfb'))]:
                p=work/(name+'-'+tag+'-'+label+'.f32')
                subprocess.run([bin/'iree-run-module','--device=vulkan','--module='+str(model),'--function=dbnet','--input=1x3x192x320xf32=@'+str(inp),'--output=@'+str(p)],env=env,check=True,capture_output=True)
                x=np.fromfile(p,dtype='<f4');assert x.size==61440 and np.isfinite(x).all();vals[label]=x;hashes[label]=sha(p)
            a,b=vals['old'],vals['new'];y=np.fromfile(ref,dtype='<f4')
            assert hashes['old']==hashes['new'],(name,tag,np.max(abs(a-b)))
            delta=abs(b-y);tol=np.count_nonzero(delta>1e-4+1e-4*abs(y));flips=np.count_nonzero((b>np.float32(.30))!=(y>np.float32(.30)))
            if name!='packed' or tag=='size320':assert tol==0 and flips==0,(name,tag,tol,flips)
            rec[tag]={'source_image':str(inp.relative_to(KIT)),'input_sha256':sha(inp),'reference':str(ref.relative_to(KIT)),'reference_sha256':sha(ref),'same_precision_reference':name!='packed' or tag=='size320','outputs_sha256':hashes,'old_new_byte_identical':True,'finite_values':int(b.size),'independent_max_abs':float(delta.max()),'independent_outside_1e4':int(tol),'independent_mask_flips':int(flips)}
        write(HERE/(name+'-quality.json'),rec)
        print('QUALITY',name,{k:(v['old_new_byte_identical'],v['independent_max_abs']) for k,v in rec.items()},flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(check,MODELS))
    write(HERE/'manifest.json',{'compiler':subprocess.check_output([CP,'--version'],text=True).strip(),'legalize_grid_helper_sha256':sha(KIT/'pixel-next/large/legalize_grid.py'),'physical_limit_per_dim':LIMIT,'mechanism':'For oversized 1D launches only, use a 2D physical grid with identical product and fold virtual group.x = physical.x + physical.y * physical_grid_width. Every workgroup visits exactly the same original logical coordinate; y,z remain logically zero.','workgroup_and_bindings_audit':'All linked VM dispatch axes including initializer launches checked; per-launch storage-binding extents, non-target shaders and parameter archive payloads match old binaries.','models':{n:{'sha256':sha(HERE/(n+'.vmfb')),'grid_receipt':n+'-grids.json','output_receipt':n+'-quality.json'} for n in MODELS}})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path,nargs='?');args=p.parse_args()
    if args.work:main(args.work.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix='cs521-legal320-') as tmp:main(Path(tmp))
