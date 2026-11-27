"""Check that the JAX DBNet gives the same output as the PyTorch DBNet.

Run from the repository root after convert_weights.py:

    python approxmlir/check_jax_port.py

Runs both models on ICDAR2015 img_5 in FP32 on the CPU and compares the
probability maps. It also saves the prepared input to models/input_img5.npy,
which the experiment scripts use so they do not need OpenCV or PyTorch.
"""

import sys
from pathlib import Path

import cv2
import jax
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from dbnet import load_model  # scripts/dbnet.py
from preprocess import prepare_image  # scripts/preprocess.py

from dbnet_jax import dbnet, load_weights

CHECKPOINT = (
    ROOT / "models" / "dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth"
)
WEIGHTS = ROOT / "models" / "dbnet_resnet18_weights.npz"
IMAGE = ROOT / "data" / "icdar2015" / "images" / "img_5.jpg"
SAVED_INPUT = ROOT / "models" / "input_img5.npy"

# Largest allowed difference between two probabilities (both are 0 to 1).
TOLERANCE = 1e-4
MASK_THRESHOLD = 0.3  # same pixel cutoff as scripts/postprocess.py


def main():
    image = cv2.imread(str(IMAGE), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise FileNotFoundError(IMAGE)
    tensor, _ = prepare_image(image)

    with torch.inference_mode():
        expected = load_model(CHECKPOINT)(tensor).numpy()

    weights = load_weights(WEIGHTS)
    run = jax.jit(lambda x: dbnet(x, weights))
    actual = np.asarray(run(tensor.numpy()))

    difference = np.abs(actual - expected).max()
    flipped = ((actual > MASK_THRESHOLD) != (expected > MASK_THRESHOLD)).sum()

    print(f"Input shape: {tuple(tensor.shape)}")
    print(f"Largest probability difference: {difference:.2e}")
    print(f"Mask pixels that differ: {flipped} of {expected.size}")

    np.save(SAVED_INPUT, tensor.numpy())
    print(f"Saved prepared input to {SAVED_INPUT}")

    if difference > TOLERANCE:
        raise SystemExit(f"FAIL: difference is above {TOLERANCE}")
    print("PASS")


if __name__ == "__main__":
    main()
