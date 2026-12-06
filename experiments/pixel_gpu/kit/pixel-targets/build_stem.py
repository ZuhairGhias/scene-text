"""Build and verify isolated input/stem diagnostic modules using the CS 521 fixture."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

root = Path(__file__).resolve().parent
folder = root / 'stem'
folder.mkdir(exist_ok=True)
kit = root.parent
exp = Path.home() / 'workspaces/cs521-dbnet-cpu-traces'
tool = exp.parent / 'cs521-scene-text/.venv/bin'
source = exp / 'artifacts/cpu_dispatch/fixture/android-knob0.mlir'
assert hashlib.sha256(source.read_bytes()).hexdigest() == '14b5aa24ab4d3a4bf5bfac9bc133ac3f549e8d6e80d5f43aa37a1beeb3050627'
text = source.read_text().split('func.func public @dbnet(', 1)[1]
prefix = text[:text.index('    %9 = stablehlo.convolution')]
lines = prefix.splitlines()
constants = {m.group(1): l for l in lines if (m := re.match(r'\s*(%cst_\d+) = stablehlo.constant', l))}
conv_index = next(i for i,l in enumerate(lines) if l.startswith('    %0 = stablehlo.convolution'))
pool_block = '\n'.join(lines[conv_index:])
first_conv = lines[conv_index]
shape = 'tensor<1x3x192x320xf32>'
raw = (kit / 'input.f32')
x = np.fromfile(raw, dtype='<f4').reshape(1,3,192,320)
def make(name, body, value, result_type, check):
    keys = set(re.findall(r'%cst_\d+',body))
    body = '\n'.join(constants[k] for k in sorted(keys)) + '\n' + body
    func = 'module {\n  func.func public @dbnet(%arg0: ' + shape + ') -> ' + result_type + ' {\n' + body + '\n    return ' + value + ' : ' + result_type + '\n  }\n}\n'
    inp=folder/(name+'.mlir')
    inp.write_text(func)
    for target, backend, extra in [('cpu','llvm-cpu',['--iree-llvmcpu-target-cpu=host']),('gpu','vulkan-spirv',[])]:
        path = folder / (name+('-cpu' if target=='cpu' else '')+'.vmfb')
        subprocess.run([tool/'iree-compile',inp,'--iree-hal-target-backends='+backend,*extra,'-o',path],check=True)
        if target=='cpu':
            output=folder/(name+'-reference.npy')
            subprocess.run([tool/'iree-run-module','--device=local-task','--module='+str(path),'--function=dbnet','--input=1x3x192x320xf32=@'+str(raw),'--output=@'+str(output)],check=True,capture_output=True)
            y=np.load(output)
            expected=check()
            assert y.shape==expected.shape and np.allclose(y,expected,atol=1e-4,rtol=1e-4)
            y.astype('<f4',copy=False).tofile(folder/(name+'-reference.f32'))
    return name,dict(output_shape=list(y.shape),max_abs_control=float(np.max(np.abs(y-expected))),module_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
taps=Path('/tmp/cs521-lvp-layers-jw1uz4o8')
jobs=[
    ('identity','', '%arg0', shape, lambda:x),
    ('transpose','    %out = stablehlo.transpose %arg0, dims = [0, 2, 3, 1] : (tensor<1x3x192x320xf32>) -> tensor<1x192x320x3xf32>', '%out', 'tensor<1x192x320x3xf32>',lambda:np.transpose(x,(0,2,3,1))),
    ('conv7',first_conv,'%0','tensor<1x64x96x160xf32>',lambda:np.load(taps/'cpu-0.npy')),
    ('stem-pool',pool_block,'%8','tensor<1x64x48x80xf32>',lambda:np.load(taps/'cpu-8.npy'))]
with ThreadPoolExecutor(max_workers=2) as pool:
    summary = dict(pool.map(lambda args: make(*args),jobs))
(folder/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))

