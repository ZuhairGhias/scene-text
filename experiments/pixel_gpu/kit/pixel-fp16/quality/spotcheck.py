"""Compare a fresh corrected IREE CLI and batched CPU-coherent readback on four frozen rows."""
from pathlib import Path
from array import array
from itertools import chain
import argparse
import hashlib
import io
import json
import subprocess
import tarfile
import uuid
import tempfile

HERE=Path(__file__).resolve().parent
GPU=HERE.parents[1]
CACHE=Path.home()/'AppData/Local/Temp/cs521-gpu-full-icdar-v2'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def decode(data):
    a=array('f'); a.frombytes(data); assert len(a)==1*192*320; return a
def compare(actual,reference):
    count=0; flips=0; worst=0.0
    for a,b in zip(actual,reference):
        e=abs(a-b); worst=max(worst,e); count+=e>(1e-4+1e-4*abs(b)); flips+=(a>.3)!=(b>.3)
    return dict(max_abs=worst,outside_tolerance=count,mask_flips=flips)
def npypayload(data):
    assert data[:7]==b'\x93NUMPY\x01'
    n=int.from_bytes(data[8:10],'little')
    return decode(data[10+n:])
def main(serial):
    ids=['img_143','img_1','img_463','img_2']
    rows=json.loads((CACHE/'prepared.json').read_text())['entries']
    indices={r['id']:i for i,r in enumerate(rows)}
    old=GPU/'pixel-targets/runtime-flush/iree-run-module'
    meta=json.loads((GPU/'pixel-targets/runtime-flush/build.json').read_text())
    assert sha(old)==meta['binaries']['iree-run-module']
    module=GPU/'pixel-baselines/stock-im2col.vmfb'
    batch=HERE/'quality-runner-flush'; assert batch.is_file()
    adb=['adb','-s',serial]
    def call(*a,quiet=False):return subprocess.run([*adb,*map(str,a)],check=True,capture_output=quiet)
    remote='/data/local/tmp/cs521-qspot-'+uuid.uuid4().hex
    call('shell','mkdir',remote)
    dest=HERE/'results/spot-flush'
    dest.mkdir(parents=True,exist_ok=True)
    try:
        for f,name in [(old,'one'),(batch,'batch'),(module,'model.vmfb')]:call('push',f,remote+'/'+name)
        call('shell','chmod','700',remote+'/one',remote+'/batch')
        with tarfile.open(HERE/'inputs-500.tar.gz','r:gz') as packed, tempfile.TemporaryDirectory() as td:
            for i,name in enumerate(ids):
                ix=indices[name]
                data=packed.extractfile(f'{ix:04}.f32').read()
                assert hashlib.sha256(data).hexdigest()==rows[ix]['input_sha256']==sha(CACHE/(name+'.f32'))
                f=Path(td)/f'{i:04}.f32';f.write_bytes(data)
                call('push',f,remote+'/'+f.name)
        for i,n in enumerate(ids):
            call('shell', f'cd {remote} && ./one --device=vulkan --module=model.vmfb --function=dbnet --input=1x3x192x320xf32=@{i:04}.f32 --output=@one-{i:04}.out')
        call('shell',f'cd {remote} && ./batch --device=vulkan --module=model.vmfb --function=dbnet --quality_count={len(ids)} --input=1x3x192x320xf32=@current-input.f32 --output=@current-output.f32')
        details={}
        previous,=(HERE/'results/stock-im2col').glob('outputs-500-*.tar')
        with tarfile.open(previous) as t:
            for i,name in enumerate(ids):
                fp=dest/(name+'-fresh.f32');bp=dest/(name+'-batch.f32')
                call('pull',remote+f'/one-{i:04}.out',fp);call('pull',remote+f'/{i:04}.out',bp)
                fresh=decode(fp.read_bytes()); batchout=decode(bp.read_bytes()); ref=npypayload((CACHE/(name+'.npy')).read_bytes())
                broken=npypayload(t.extractfile(f'{indices[name]:04}.npy').read())
                details[name]={'input_sha256':rows[indices[name]]['input_sha256'],'fresh_sha256':sha(fp),'batch_sha256':sha(bp),'fresh_vs_cpu':compare(fresh,ref),'batch_vs_fresh':compare(batchout,fresh),'uncorrected_vs_fresh':compare(broken,fresh)}
        (dest/'checks.json').write_text(json.dumps(dict(corrected_cli_sha256=sha(old),corrected_batch_sha256=sha(batch),vmfb_sha256=sha(module),checks=details),indent=2)+'\n')
        print(json.dumps(details))
    finally:
        assert remote.startswith('/data/local/tmp/cs521-qspot-') and len(remote.rsplit('-',1)[1])==32
        call('shell','rm','-rf',remote)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--serial',required=True);main(p.parse_args().serial)
