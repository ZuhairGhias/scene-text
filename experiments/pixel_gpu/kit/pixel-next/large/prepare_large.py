"""Freeze the same ICDAR source at both sizes and export exact DBNet at 640x384."""
import argparse, hashlib, json, os, sys
from pathlib import Path
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
import cv2, jax, jax.export, numpy as np, torch

OUT=Path(__file__).resolve().parent
CS=Path.home()/'workspaces/cs521-scene-text'
TRACES=CS.parent/'cs521-dbnet-cpu-traces'
FROZEN=CS/'results/icdar2015_validation'
CHECKPOINT=CS/'models/dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth'
IMAGE='img_260'
sys.path[:0]=[str(FROZEN/'scripts_used'),str(TRACES/'approxmlir')]
from dbnet import load_model, prepare_image
from dbnet_jax import dbnet as jax_dbnet, stage as jax_stage

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(x,p):
    y=np.asarray(x.detach().cpu() if isinstance(x,torch.Tensor) else x,dtype='<f4')
    assert np.isfinite(y).all(); y.tofile(p)
def prepare(work):
    torch.set_num_threads(4);cv2.setNumThreads(1)
    work.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((FROZEN/'dataset_manifest.json').read_text())
    rec,=[r for r in metadata if r['id']==IMAGE]
    src=CS/'data/icdar2015/images'/(IMAGE+'.jpg')
    assert sha(src)==rec['image_sha256']
    bgr=cv2.imread(str(src),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert bgr.shape==(720,1280,3)
    model,weights_meta=load_model(CHECKPOINT)
    sd={k:v.numpy().copy() for k,v in model.state_dict().items() if not k.endswith('num_batches_tracked')}
    input_shapes={}
    def named_stage3(x): return jax_stage(x,sd,3)
    named_stage3.__name__='stage3'
    exact=jax.jit(named_stage3)
    def use_stage(x,weights,n): return exact(x) if n==3 else jax_stage(x,weights,n)
    def full(x):return jax_dbnet(x,sd,use_stage)
    for width,height,suffix in [(320,192,'-320'),(640,384,'')]:
        tensor,meta=prepare_image(bgr,max_long=width,max_short=height)
        assert meta['resized_hw']==[width*9//16,width] and list(tensor.shape)==[1,3,height,width]
        assert torch.all(tensor[:,:,meta['resized_hw'][0]:,:]==0)
        write(tensor,OUT/f'input{suffix}.f32')
        with torch.inference_mode():write(model(tensor),OUT/f'reference{suffix}.f32')
        # Independent mixed-precision oracle: cast both convolution operands to half,
        # then expand to FP32 for multiply/accumulate and retain FP32 surrounding ops.
        convs=[model.neck.smooth_convs[0].conv,model.det_head.binarize[0]]
        original=[mod.weight.detach().clone() for mod in convs]
        handles=[]
        try:
            def round_input(mod,args):return (args[0].half().float(),)
            with torch.inference_mode():
                for mod in convs:
                    mod.weight.copy_(mod.weight.half().float())
                    handles.append(mod.register_forward_pre_hook(round_input))
                write(model(tensor),work/f'pytorch-mixed{suffix}.f32')
        finally:
            for h in handles:h.remove()
            with torch.no_grad():
                for mod,w in zip(convs,original):mod.weight.copy_(w)
        # Re-export from an actual input shape. Keep all weights fixed. The inactive
        # original ApproxMLIR knob alternative is irrelevant for this exact path.
        abstract=jax.ShapeDtypeStruct(tuple(tensor.shape),np.float32)
        mod=jax.export.export(jax.jit(full))(abstract).mlir_module()
        assert mod.count('func.func public @main(')==1
        srcmlir=work/f'stock{suffix}.mlir'
        srcmlir.write_text(mod.replace('func.func public @main(','func.func public @dbnet('))
        input_shapes[str(width)]=dict(meta, input_sha256=sha(OUT/f'input{suffix}.f32'),pytorch_reference_sha256=sha(OUT/f'reference{suffix}.f32'),pytorch_mixed_sha256=sha(work/f'pytorch-mixed{suffix}.f32'),export_sha256=sha(srcmlir))
        print('prepared and exported',width,input_shapes[str(width)],flush=True)
    prep=json.loads((Path('/mnt/c/Users/zuhai/AppData/Local/Temp/cs521-gpu-full-icdar-v2/prepared.json')).read_text())
    row,=[r for r in prep['entries'] if r['id']==IMAGE]
    assert row['input_sha256']==input_shapes['320']['input_sha256']
    out=dict(source_image=str(src),image_id=IMAGE,image_sha256=sha(src),manifest_sha256=sha(FROZEN/'dataset_manifest.json'),checkpoint=str(CHECKPOINT),checkpoint_sha256=sha(CHECKPOINT),weights_info=weights_meta,comparison_small_cached_input_verified=True,project_preprocessor_sha256=sha(FROZEN/'scripts_used/dbnet.py'),project_jax_implementation_sha256=sha(TRACES/'approxmlir/dbnet_jax.py'),sizes=input_shapes)
    (OUT/'fixture.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scratch',type=Path);prepare(p.parse_args().scratch)
