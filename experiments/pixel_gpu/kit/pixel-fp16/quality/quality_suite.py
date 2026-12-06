"""Serial on-device captures with shared inputs, parallel host-side scoring and provenance."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import uuid

HERE=Path(__file__).resolve().parent
GPU=HERE.parents[1]
ROOT=HERE.parent
WIN_PYTHON='/home/zuhair/workspaces/cs521-scene-text/.venv/bin/python'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def unix(path):
    path=path.resolve()
    return '/mnt/'+path.drive[0].lower()+'/'+path.as_posix()[3:]
def command(args,**kwargs): return subprocess.run([str(x) for x in args],check=True,**kwargs)
def evaluate(archive,model,n,out,base):
    args=['wsl','-d','Ubuntu-24.04','--',WIN_PYTHON,unix(HERE/'dataset_quality.py'),'evaluate',str(n),'--archive',unix(archive),'--module',unix(model),'--out',unix(out)]
    if base:args.extend(['--reference-archive',unix(base[0]),'--reference-module',unix(base[1])])
    res=command(args,capture_output=True,text=True)
    print('scored',out, res.stdout.strip(),flush=True)
def main(serial,jobs,previous):
    adb=['adb','-s',serial]
    def call(*args,**kwargs):return command([*adb,*args],**kwargs)
    if call('shell','getprop','ro.product.model',capture_output=True).stdout.strip()!=b'Pixel 10 Pro':raise RuntimeError('Wrong device')
    tag=uuid.uuid4().hex
    remote='/data/local/tmp/cs521-qsuite-'+tag
    def shell(line):call('shell',line)
    shared={}
    for count,label,vmfb in jobs:
        assert re.fullmatch(r'[A-Za-z0-9_-]+',label) and vmfb.is_file() and count in (24,500)
    base=previous
    run=HERE/'quality-runner-flush'; run_hash=digest(run)
    call('shell','mkdir',remote)
    executor=ThreadPoolExecutor(max_workers=2)
    futures=[]
    try:
        call('push',run,remote+'/runner');call('shell','chmod','700',remote+'/runner')
        for count,label,vmfb in jobs:
            if count not in shared:
                src=HERE/f'inputs-{count}.tar.gz'
                rdir=f'{remote}/input-{count}'; call('shell','mkdir',rdir)
                call('push',src,rdir+'/inputs.tar.gz')
                shell(f'cd {rdir} && tar -xzf inputs.tar.gz')
                shared[count]=(rdir,digest(src))
            rdir,ihash=shared[count]
            print('capture_started',label,count,flush=True)
            call('push',vmfb,remote+'/model.vmfb')
            dest=HERE/'results'/label; dest.mkdir(parents=True,exist_ok=True)
            archive=dest/f'outputs-{count}-{tag}.tar'
            begin=time.monotonic()
            cmd=f'cd {rdir} && {remote}/runner --device=vulkan --module={remote}/model.vmfb --function=dbnet --quality_count={count} --input=1x3x192x320xf32=@current-input.f32 --output=@current-output.f32'
            proc=call('shell',cmd,capture_output=True)
            if proc.stdout.count(b'EXEC @dbnet')!=count:raise RuntimeError('Unexpected invocation count')
            seconds=time.monotonic()-begin
            shell(f'cd {rdir} && tar -cf outputs.tar *.out')
            call('pull',rdir+'/outputs.tar',archive)
            receipt={'device':'Pixel 10 Pro','count':count,'runner_sha256':run_hash,'candidate':vmfb.name,'module_sha256':digest(vmfb),'input_sha256':ihash,'output_sha256':digest(archive),'gpu_loop_wall_seconds_including_IO':seconds}
            archive.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
            print('capture_finished',label,count,round(seconds,1),archive,flush=True)
            futures.append(executor.submit(evaluate,archive,vmfb,count,dest/'quality-vs-cpu.json',None))
            if label=='stock-im2col-flush':
                base=(archive,vmfb)
            elif base:
                futures.append(executor.submit(evaluate,archive,vmfb,count,dest/'quality-vs-pixel.json',base))
    finally:
        assert remote.endswith(tag) and len(tag)==32
        call('shell','rm','-rf',remote)
        print('DEVICE_RELEASED',flush=True)
        executor.shutdown(wait=True)
    for future in futures:future.result()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial',required=True)
    parser.add_argument('--job',action='append',help='count,label,path to VMFB (relative to this directory)',required=True)
    parser.add_argument('--prior-fp32-archive',type=Path)
    a=parser.parse_args(); jobs=[]
    for item in a.job:
        cnt,label,vm=item.split(',',2)
        jobs.append((int(cnt),label,HERE/vm))
    base=(a.prior_fp32_archive,GPU/'pixel-baselines/stock-im2col.vmfb') if a.prior_fp32_archive else None
    main(a.serial,jobs,base)
