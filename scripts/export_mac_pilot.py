"""Export a saved small reference input with explicit f32 external boundaries.

The fp16 variant uses unchanged pretrained weights rounded to fp16 and casts
inside the graph. This is a stock precision control, not a compiler contribution.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import onnx
import torch
from dbnet import load_model, sha256


class PrecisionBoundary(torch.nn.Module):
    def __init__(self, model, half):
        super().__init__()
        self.model = model.half() if half else model
        self.half_precision = half

    def forward(self, x):
        return self.model(x.half() if self.half_precision else x).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fp16', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use a fresh directory')
    torch.set_num_threads(2)
    x = torch.from_numpy(np.load(args.baseline / 'input.npy'))
    if x.numel() > 3 * 192 * 320:
        raise ValueError('This pilot export is limited to the small workload')
    model, weights = load_model()
    reference = json.loads((args.baseline / 'profile.json').read_text())
    if weights['checkpoint_sha256'] != reference['metadata']['checkpoint_sha256']:
        raise ValueError('Checkpoint mismatch')
    model = PrecisionBoundary(model, args.fp16).eval()
    args.output.mkdir(parents=True)
    with torch.inference_mode():
        probability = model(x).numpy()
        if not np.isfinite(probability).all():
            raise ValueError('Nonfinite PyTorch output')
        np.save(args.output / 'pytorch_probability.npy', probability)
        torch.onnx.export(model, x, str(args.output / 'dbnet.onnx'),
                          input_names=['image'], output_names=['probability'],
                          opset_version=17, dynamo=False, do_constant_folding=True)
    graph = onnx.load(args.output / 'dbnet.onnx')
    graph.graph.name = 'dbnet'
    onnx.checker.check_model(graph)
    onnx.save(graph, args.output / 'dbnet.onnx')
    command = [str(Path(sys.executable).parent/'iree-import-onnx'),
               str(args.output/'dbnet.onnx'), '-o', str(args.output/'dbnet.mlir')]
    subprocess.run(command, check=True, timeout=60)
    (args.output / 'manifest.json').write_text(json.dumps({
        **weights, 'input_sha256':sha256(args.baseline/'input.npy'),
        'input_shape':list(x.shape), 'precision':'fp16' if args.fp16 else 'fp32',
        'external_abi':'f32 input and output', 'source_sha256':sha256(Path(__file__)),
        'command':[sys.executable,*sys.argv], 'import_command':command,
    },indent=2)+'\n')


if __name__ == '__main__':
    main()
