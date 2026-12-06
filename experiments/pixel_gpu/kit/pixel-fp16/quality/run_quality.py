"""Run a quality batch via Windows ADB. Serial and module are explicit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import uuid

HERE=Path(__file__).resolve().parent
def hash_file(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def run(serial,module,count,label):
    if not label.replace('-','').replace('_','').isalnum(): raise ValueError('Use a simple run label')
    adb=['adb','-s',serial]
    def call(*args,quiet=False):
        return subprocess.run([*adb,*map(str,args)],check=True,capture_output=quiet)
    src=HERE/f'inputs-{count}.tar.gz'
    assert src.is_file() and module.is_file()
    model=call('shell','getprop','ro.product.model',quiet=True).stdout.decode().strip()
    if model!='Pixel 10 Pro': raise RuntimeError('Expected enrolled Pixel 10 Pro, got '+model)
    tag=uuid.uuid4().hex[:16]
    remote='/data/local/tmp/cs521-qual-'+tag
    result=HERE/'results'/label
    result.mkdir(parents=True,exist_ok=True)
    dest=result/f'outputs-{count}-{tag}.tar'
    times={}
    def stage(name,fn):
        start=time.perf_counter(); val=fn(); times[name]=time.perf_counter()-start
        print(name,round(times[name],2),'s',flush=True); return val
    call('shell','mkdir',remote)
    try:
        stage('push_runner',lambda:call('push',HERE/'quality-runner-flush',remote+'/quality-runner'))
        stage('push_module',lambda:call('push',module,remote+'/model.vmfb'))
        stage('push_inputs',lambda:call('push',src,remote+'/inputs.tar.gz'))
        call('shell','chmod','700',remote+'/quality-runner')
        stage('unpack_inputs',lambda:call('shell','tar','-xzf',remote+'/inputs.tar.gz','-C',remote))
        command=(f'cd {remote} && ./quality-runner --device=vulkan --module=model.vmfb --function=dbnet'
                 f' --quality_count={count} --input=1x3x192x320xf32=@current-input.f32 --output=@current-output.f32')
        stage('infer',lambda:call('shell',command))
        stage('pack_results',lambda:call('shell',f'cd {remote} && tar -cf outputs.tar *.out'))
        stage('pull_results',lambda:call('pull',remote+'/outputs.tar',dest))
        receipt={'device':model,'backend':'vulkan','count':count,'module_sha256':hash_file(module),'runner_sha256':hash_file(HERE/'quality-runner-flush'),'input_archive_sha256':hash_file(src),'output_archive_sha256':hash_file(dest),'stage_seconds':times}
        dest.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('Saved',dest,flush=True)
    finally:
        assert remote.startswith('/data/local/tmp/cs521-qual-') and len(tag)==16
        call('shell','rm','-rf',remote)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serial',required=True);p.add_argument('--module',required=True,type=Path);p.add_argument('--count',type=int,required=True);p.add_argument('--label',required=True)
    a=p.parse_args(); run(a.serial,a.module,a.count,a.label)
