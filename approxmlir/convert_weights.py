"""Save the pretrained PyTorch DBNet weights as a NumPy .npz file for JAX.

Run from the repository root (environment: the project's uv environment):

    uv run --locked python approxmlir/convert_weights.py

Reads the checkpoint that models/download_model.sh downloads and writes
models/dbnet_resnet18_weights.npz. Names are kept exactly as in PyTorch.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from dbnet import load_model  # scripts/dbnet.py

CHECKPOINT = (
    ROOT / "models" / "dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth"
)
OUTPUT = ROOT / "models" / "dbnet_resnet18_weights.npz"


def main():
    # load_model already drops the training-only parts and checks every name.
    model = load_model(CHECKPOINT)

    weights = {
        name: tensor.numpy()
        for name, tensor in model.state_dict().items()
        # BatchNorm's update counter is not used for inference.
        if not name.endswith("num_batches_tracked")
    }

    np.savez(OUTPUT, **weights)
    print(f"Saved {len(weights)} arrays to {OUTPUT}")


if __name__ == "__main__":
    main()
