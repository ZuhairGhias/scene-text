"""Generate FP32 and rounded-operand PyTorch references for the DBNet timing image."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from dbnet import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    x = torch.from_numpy(np.fromfile(args.input, "<f4").reshape(1, 3, 192, 320))
    model = load_model(args.checkpoint)
    with torch.inference_mode():
        model(x).numpy().tofile(args.out / "control.f32")
        for layer in (model.neck.smooth_convs[0].conv, model.det_head.binarize[0]):
            layer.weight.copy_(layer.weight.half().float())
            layer.register_forward_pre_hook(lambda module, inputs: (inputs[0].half().float(),))
        model(x).numpy().tofile(args.out / "mixed.f32")


if __name__ == "__main__":
    main()
