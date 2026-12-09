import sys, os, json, tarfile, hashlib, subprocess, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--output',required=True,type=Path)
args=parser.parse_args()
OUT=args.output.resolve()
OUT.mkdir(parents=True,exist_ok=False)
APPROX=ROOT/'results/approxmlir_android_stage3_2026-11-28/approxMLIR'
sys.path[:0]=[str(ROOT/'approxmlir'),str(ROOT/'scripts'),str(APPROX/'runtime')]
os.environ['APPROX_OPT_ML']=str(APPROX/'build-pinned/bin/approx-opt')
import cv2, numpy as np, torch
from preprocess import prepare_image
from run_knob import build_annotated_mlir, called_stage_functions
from dbnet_jax import load_weights
import approx_runtime
with tarfile.open(ROOT/'data/cache/mini_icdar2015.tar.gz') as t:
    raw=t.extractfile('mini_icdar2015/test/img_2.jpg').read()
(OUT/'img_2.jpg').write_bytes(raw)
x,meta=prepare_image(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR))
x=x.numpy()
assert x.shape==(1,3,736,1312), x.shape
np.save(OUT/'input.npy',x)
manifest={'input': 'mini_icdar2015/test/img_2.jpg; teammate img_5 unavailable locally', 'preprocessing':meta,'image_sha256':hashlib.sha256(raw).hexdigest(),'input_sha256':hashlib.sha256((OUT/'input.npy').read_bytes()).hexdigest(),'stage':3,'weights_sha256':hashlib.sha256((ROOT/'models/dbnet_resnet18_weights.npz').read_bytes()).hexdigest()}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('Input prepared',x.shape,flush=True)
w=load_weights(ROOT/'models/dbnet_resnet18_weights.npz')
compiler=ROOT/'android_benchmark_apk/build/compiler-3.13/bin/iree-compile'
for knob in (0,1):
    prefix=OUT/f'knob{knob}'
    print('Exporting knob',knob,flush=True)
    annotated=build_annotated_mlir(x,w,3,knob)
    prefix.with_suffix('.annotated.mlir').write_text(annotated)
    transformed=approx_runtime.compile(annotated)
    prefix.with_suffix('.transformed.mlir').write_text(transformed)
    print('Stage calls:', called_stage_functions(transformed,3),flush=True)
    wrapper=transformed.split('func.func private @stage3',1)[1]
    expected='__internal_stage3' if knob==0 else 'approx_stage3_1'
    assert re.findall(r'call @(\w+)\(',wrapper)==[expected]
    transformed=re.sub(r'module @\w+', 'module @module', transformed,count=1).replace('@main(', '@dbnet(')
    prefix.with_suffix('.mlir').write_text(transformed)
    command=[str(compiler),str(prefix.with_suffix('.mlir')),'--iree-input-type=stablehlo','--iree-hal-target-backends=llvm-cpu','--iree-llvmcpu-target-triple=aarch64-none-linux-android29','--iree-llvmcpu-target-cpu=generic',f'--iree-hal-dump-executable-files-to={OUT/f"knob{knob}_executables"}','-o',str(prefix.with_suffix('.vmfb'))]
    (OUT/f'knob{knob}_compile_command.json').write_text(json.dumps(command,indent=2))
    print('Compiling knob',knob,flush=True)
    with (OUT/f'knob{knob}_compile.log').open('w') as log: subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Ready knob',knob,flush=True)
