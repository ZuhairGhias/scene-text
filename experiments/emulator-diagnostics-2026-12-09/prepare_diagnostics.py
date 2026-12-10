from pathlib import Path as _ExperimentPath
if _ExperimentPath(__file__).resolve().parent.parent.name != "results":
    raise SystemExit("Copy this snapshot into a fresh results/<run> directory before executing it.")
import os,sys,json,re,subprocess,pathlib
R=pathlib.Path(__file__).resolve().parents[2];O=pathlib.Path(__file__).resolve().parent
A=R/'results/approxmlir_android_stage3_2026-11-28/approxMLIR'
sys.path[:0]=[str(R/'approxmlir'),str(R/'scripts'),str(A/'runtime')]
os.environ['APPROX_OPT_ML']=str(A/'build-pinned/bin/approx-opt')
import approx_runtime,cv2,numpy as np
from run_knob import build_annotated_mlir,stage_input
from dbnet_jax import load_weights,stage
from iree_utils import export_mlir,fp16_stage
from preprocess import prepare_image
w=load_weights(R/'models/dbnet_resnet18_weights.npz')
image=cv2.imread(str(R/'results/stage3_fullsize_2026-12-09/img_2.jpg'))
compiler=R/'android_benchmark_apk/build/compiler-3.13/bin/iree-compile'
for size in ['small','full']:
 p=O/size;p.mkdir(exist_ok=True)
 x=prepare_image(image,max_long=320,max_short=192)[0].numpy() if size=='small' else np.load(R/'results/stage3_fullsize_2026-12-09/input.npy')
 assert x.shape==((1,3,192,320) if size=='small' else (1,3,736,1312))
 np.save(p/'input.npy',x)
 sx=stage_input(x,w,3);np.save(p/'stage-input.npy',sx)
 for scope in (['whole','stage'] if size=='small' else ['stage']):
  for k in [0,1]:
   print('Export',size,scope,k,flush=True)
   if scope=='whole': text=approx_runtime.compile(build_annotated_mlir(x,w,3,k))
   else: text=export_mlir((lambda a:stage(a,w,3)) if k==0 else (lambda a:fp16_stage(a,w,3)),sx)
   text=re.sub(r'module @\w+','module @module',text,count=1).replace('@main(','@dbnet(')
   mlir=p/f'{scope}-k{k}.mlir';mlir.write_text(text)
   for mode in ['generic','native']:
    output=p/f'{scope}-k{k}-{mode}.vmfb'
    c=[str(compiler),str(mlir),'--iree-input-type=stablehlo','--iree-hal-target-backends=llvm-cpu','--iree-llvmcpu-target-triple=aarch64-none-linux-android29','--iree-llvmcpu-target-cpu=generic']
    if mode=='native':c+=['--iree-llvmcpu-target-cpu-features=+fullfp16']
    c+=['-o',str(output)]
    output.with_suffix('.command.json').write_text(json.dumps(c,indent=2))
    with output.with_suffix('.compile.log').open('w') as log:subprocess.run(c,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Ready',output.name,flush=True)
