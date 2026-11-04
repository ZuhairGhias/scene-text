"""Run pretrained DBNet on one ICDAR2015 image and preview its probabilities."""

from pathlib import Path

import cv2
import numpy as np
import torch

from dbnet import load_model
from preprocess import prepare_image

from postprocess import make_text_mask
from postprocess import make_text_mask, find_text_contours, approximate_contour, score_polygon

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Save the full probability array and an unpadded grayscale preview."""
    image_path = ROOT / "data/icdar2015/images/img_5.jpg"

    # Keep stored pixel orientation aligned with annotation coordinates.
    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if image is None:
        raise FileNotFoundError(image_path)

    tensor, meta = prepare_image(image)
    model = load_model(
        ROOT / "models"
        / "dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth"
    )

    with torch.inference_mode():
        probability = model(tensor)[0].numpy()

    output_dir = ROOT / "results" / image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "probability.npy", probability)

    # Remove padding for display; retain original probabilities in the NPY file.
    height, width = meta["resized_hw"]
    preview = (probability[:height, :width] * 255).round().astype(np.uint8)
    if not cv2.imwrite(str(output_dir / "probability.png"), preview):
        raise OSError("Could not save probability preview")

    mask = make_text_mask(probability)
    if not cv2.imwrite(
        str(output_dir / "mask.png"), mask[:height, :width]
    ):
        raise OSError("Could not save text mask")

    contours = find_text_contours(mask)

    polygons = []
    for contour in contours:
        points = approximate_contour(contour)
        if len(points) >= 4:
            polygons.append(points)

    scores = [score_polygon(probability, points) for points in polygons]
    
    print(
        f"{image_path.name}: {len(contours)} contours, "
        f"{len(polygons)} polygons\n"
        f"  Input: {tuple(tensor.shape)} | map: {probability.shape}\n"
        f"  Scores: {', '.join(f'{score:.3f}' for score in scores)}\n"
        f"  Saved: {output_dir}"
    )


if __name__ == "__main__":
    main()