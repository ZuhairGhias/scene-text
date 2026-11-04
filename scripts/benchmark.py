"""Measure warmed CPU/GPU network latency, excluding setup and postprocessing."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from dbnet import load_model
from preprocess import prepare_image

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Print median and p90 latency for the fixed image-5 workload."""
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    # Keep the initial control in FP32 with consistent backend settings.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    image = cv2.imread(
        str(ROOT / "data/icdar2015/images/img_5.jpg"),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if image is None:
        raise FileNotFoundError("Could not read img_5.jpg")

    tensor, _ = prepare_image(image)
    model = load_model(
        ROOT / "models"
        / "dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth"
    )

    print(f"PyTorch: {torch.__version__}")
    print(f"Input: {tuple(tensor.shape)}, FP32, CPU threads: 4")

    configurations = [("cpu", 5, 20)]
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        configurations.append(("cuda", 10, 50))

    for device, warmups, repeats in configurations:
        model = model.to(device)
        batch = tensor.to(device)

        with torch.inference_mode():
            for _ in range(warmups):
                model(batch)

            samples_ms = []
            for _ in range(repeats):
                if device == "cuda":
                    torch.cuda.synchronize()

                start = perf_counter()
                model(batch)

                if device == "cuda":
                    torch.cuda.synchronize()

                samples_ms.append((perf_counter() - start) * 1000)

        print(
            f"{device}: median {np.median(samples_ms):.2f} ms, "
            f"p90 {np.percentile(samples_ms, 90):.2f} ms "
            f"({warmups} warmups, {repeats} samples)"
        )


if __name__ == "__main__":
    main()