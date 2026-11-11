"""Capture a pretrained DBNet layer3 input and its PyTorch FP32 output."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dbnet import load_model
from preprocess import prepare_image


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture_reference(model, prepared: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Record the input and output of the actual layer during detector inference."""
    captured = []

    def capture(_layer, args, output):
        # Copy before subsequent layers can reuse or mutate the buffers.
        captured.append((args[0].numpy().copy(), output.numpy().copy()))

    with torch.inference_mode(), model.backbone.layer3.register_forward_hook(capture):
        model(prepared)
    (stage_input, stage_output), = captured
    return stage_input, stage_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="verified MMOCR checkpoint from models/download_model.sh")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="new directory for the reference arrays and metadata")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    torch.set_num_threads(args.threads)
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise FileNotFoundError(args.image)
    prepared, _ = prepare_image(image)
    model = load_model(args.checkpoint)
    stage_input, stage_output = capture_reference(model, prepared)
    with torch.inference_mode():
        replay = model.backbone.layer3(torch.from_numpy(stage_input)).numpy()
    np.testing.assert_array_equal(replay, stage_output, strict=True)

    args.output.mkdir(parents=True)
    np.save(args.output / "stage_input.npy", stage_input)
    np.save(args.output / "stage_output.npy", stage_output)
    metadata = {
        "stage": "backbone.layer3",
        "checkpoint": {"name": args.checkpoint.name, "sha256": sha256(args.checkpoint)},
        "image": {"name": args.image.name, "sha256": sha256(args.image)},
        "pytorch": torch.__version__,
        "threads": args.threads,
        "input_shape": list(stage_input.shape),
        "output_shape": list(stage_output.shape),
        "dtype": stage_input.dtype.name,
    }
    (args.output / "reference.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"PASS: layer3 replay matched {stage_input.shape} -> {stage_output.shape}")


if __name__ == "__main__":
    main()
