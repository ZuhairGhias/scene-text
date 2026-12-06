"""Independently confirm grids reported by a real host Vulkan queue; no hardware performance inference."""
import hashlib, json, os, subprocess, tempfile
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
KIT=HERE.parents[1]
BIN=Path.home()/'workspaces/cs521-scene-text/.venv/bin'
ICD='/usr/share/vulkan/icd.d/lvp_icd.json'
def check(name):
    rec=json.loads((HERE/(name+'-grids.json')).read_text())
    vm=HERE/(name+'.vmfb')
    with vm.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==rec['legal_vmfb_sha256']
    env={**os.environ,'VK_DRIVER_FILES':ICD,'VK_ICD_FILENAMES':ICD}
    with tempfile.TemporaryDirectory(prefix='cs521-legal320-trace-') as tmp:
        d=Path(tmp); cap=d/'actual.ireeprof';out=d/'output.f32'
        subprocess.run([BIN/'iree-run-module','--device=vulkan','--module='+str(vm),'--function=dbnet','--input=1x3x192x320xf32=@'+str(KIT/'input.f32'),'--output=@'+str(out),'--device_profiling_mode=dispatch-events,queue-events,executable-metadata','--device_profiling_output='+str(cap)],check=True,capture_output=True,env=env)
        quality=json.loads((HERE/(name+'-quality.json')).read_text())
        assert hashlib.sha256(out.read_bytes()).hexdigest()==quality['frozen']['outputs_sha256']['new']
        lines=subprocess.check_output([BIN/'iree-profile','export','--format=ireeperf-jsonl',cap],text=True).splitlines()
        events=[r for l in lines if (r:=json.loads(l)).get('record_type')=='dispatch_event']
        actual=[e['workgroup_count'] for e in events]
        assert events and all(e['valid'] and all(0<x<=65535 for x in e['workgroup_count']) for e in events)
        expected=rec['all_final_grids']
        assert actual==expected[:len(actual)] or actual==expected[-len(actual):],(name,len(actual),len(expected),[(i,a,b) for i,(a,b) in enumerate(zip(actual,expected)) if a!=b][:5])
        observed=[{'export':e['key'],'grid':e['workgroup_count']} for e in events if e['workgroup_count'][1]>1 and e['key'] in {r['export'] for r in rec['edits']}]
        assert len(observed)==len(rec['changed_launches'])
        (HERE/(name+'-runtime-grids.json')).write_text(json.dumps({'module_sha256':rec['legal_vmfb_sha256'],'driver':'Mesa llvmpipe CPU Vulkan','captured_inference_dispatches':len(events),'static_inference_and_initializer_launches':len(expected),'grid_sequence_matches_compiled_VM':True,'output_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'remapped_runtime_launches':observed},indent=2)+'\n')
        print('RUNTIME',name,len(actual),len(expected),observed,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as p:list(p.map(check,['stock','head','stage4','packed']))
