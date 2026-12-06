"""Build the CS 521 stage-2 convolution ablation using the previously verified graph."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

output = Path(__file__).resolve().parent
checkout = Path.home() / 'workspaces/cs521-dbnet-cpu-traces'
helper_dir = checkout / 'experiments/cpu_dispatch'
sys.dont_write_bytecode = True
sys.path.insert(0, str(helper_dir))
from conv_gemm import Region, rewrite

source = Path(sys.argv[1])
compiler = Path.home() / 'workspaces/cs521-scene-text/.venv/bin/iree-compile'
variant = 's2-neck-s3-stage4-phase'
sites = (('%46', '%45', '%cst_20'), ('%59', '%58', '%cst_26'), ('%66', '%65', '%cst_29'))
region = Region(128, 128, 24, 40, sites)

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

if sha(source) != '6591ed0653e1eb5548335f0f321902f9639f233b6071e500e5b40403cd697202':
    raise ValueError('Expected the verified neck-s3-stage4-phase graph')
before = source.read_text()
after = rewrite(before, region)
if before.count('stablehlo.convolution') - after.count('stablehlo.convolution') != 3:
    raise ValueError('Expected exactly three replaced convolutions')
if after.count('stablehlo.dot_general') - before.count('stablehlo.dot_general') != 3:
    raise ValueError('Expected exactly three new matrix products')
flags = ['--iree-hal-target-backends=vulkan-spirv']
binary = output / (variant+'.vmfb')
evidence_file = output / 's2-build.json'
if binary.exists() or evidence_file.exists():
    raise FileExistsError(f'Result already present in {output}')
with tempfile.TemporaryDirectory(prefix='cs521-s2-') as tmp:
    transformed = Path(tmp) / (variant+'.mlir')
    transformed.write_text(after)
    transformed_sha = sha(transformed)
    subprocess.run([compiler, transformed, *flags, '-o', binary], check=True)

evidence = dict(variant=variant, baseline='neck-s3-stage4-phase', kernel='3x3 stride 1, same padding', sites=sites,
    operation='For each convolution multiply FP32 filters [128,1152] by patches [1152,960], then reshape output to [1,128,24,40].',
    compiler=subprocess.check_output([compiler,'--version'],text=True).strip(), compiler_flags=flags,
    input_source=str(source), source_sha256=sha(source), transformed_sha256=transformed_sha, helper_sha256=sha(helper_dir/'conv_gemm.py'),
    recipe_sha256=sha(Path(__file__)), output_sha256=sha(binary), reproduction='Run build_neck_s3.py to recreate the predecessor, then run python3 build_s2.py /tmp/cs521-gpu-combined-v1/neck-s3-stage4-phase.mlir from the experiment directory.')
evidence_file.write_text(json.dumps(evidence,indent=2)+'\n')
print(binary, evidence['output_sha256'])
