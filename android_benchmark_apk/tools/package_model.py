#!/usr/bin/env python3
"""Package an already compiled VMFB; the APK validates shape/ABI/hash before running."""
import argparse, hashlib, json, zipfile
from pathlib import Path
REVISION='e4a3b0405d7d23554da26403658d0e8c3c5ecf25'
def manifest(model, abi, name, variant, fixture, settings):
    if abi not in ('arm64-v8a','x86_64'): raise ValueError('unsupported ABI')
    if fixture not in ('dbnet-small-v1','addition-v1'): raise ValueError('unsupported fixture')
    if not settings: raise ValueError('compilation settings are required')
    addition=fixture=='addition-v1'
    return dict(format_version=1,name=name,variant=variant,runtime_revision=REVISION,
        target_abi=abi,cpu_target='generic',entry_point='module.add' if addition else 'module.dbnet',
        fixture_id=fixture,input_count=2 if addition else 1,input_shape=[4] if addition else [1,3,192,320],
        output_shape=[4] if addition else [1,192,320],input_dtype='float32',output_dtype='float32',
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),compilation_settings=settings)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('--abi',required=True,choices=['arm64-v8a','x86_64'])
    p.add_argument('--name',required=True);p.add_argument('--variant',default='fp32')
    p.add_argument('--fixture',default='dbnet-small-v1',choices=['dbnet-small-v1','addition-v1'])
    p.add_argument('--compilation-json',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();m=manifest(a.model,a.abi,a.name,a.variant,a.fixture,json.loads(a.compilation_json.read_text()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps(m,indent=2));z.write(a.model,'model.vmfb')
    print(a.output)
if __name__=='__main__':main()
