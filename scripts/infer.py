"""Run pretrained DBNet on one ICDAR2015 image and preview its probabilities."""

from pathlib import Path

import cv2
import numpy as np
import torch
import json

from dbnet import load_model
from preprocess import prepare_image

from postprocess import make_text_mask
from postprocess import (
    make_text_mask,
    find_text_contours,
    approximate_contour,
    score_polygon,
    expand_polygon,
    fit_text_box,
)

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
        ROOT
        / "models"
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
    if not cv2.imwrite(str(output_dir / "mask.png"), mask[:height, :width]):
        raise OSError("Could not save text mask")

    contours = find_text_contours(mask)

    polygons = []
    for contour in contours:
        points = approximate_contour(contour)
        if len(points) >= 4:
            polygons.append(points)

    scores = [score_polygon(probability, points) for points in polygons]

    regions = []
    for points, score in zip(polygons, scores):
        # Match MMOCR's default minimum region confidence.
        if score < 0.3:
            continue

        expanded = expand_polygon(points)
        if expanded is not None:
            regions.append({"points": expanded, "score": score})

    boxes = []
    for region in regions:
        points = fit_text_box(region["points"])
        if points is not None:
            boxes.append({"points": points, "score": region["score"]})

    # Undo resizing; padding did not change the coordinate origin.
    scale = np.asarray(meta["scale_xy"], dtype=np.float32)
    detections = [
        {
            "quad": (box["points"] / scale).tolist(),
            "score": box["score"],
        }
        for box in boxes
    ]

    with (output_dir / "detections.json").open("w") as stream:
        json.dump(detections, stream, indent=2)

    annotated = image.copy()
    original_contours = [
        np.rint(contour / scale).astype(np.int32) for contour in contours
    ]
    cv2.drawContours(annotated, original_contours, -1, (0, 255, 255), 1)

    for detection in detections:
        corners = np.rint(detection["quad"]).astype(np.int32).reshape(4, 1, 2)
        cv2.polylines(annotated, [corners], True, (0, 255, 0), 2)

    if not cv2.imwrite(str(output_dir / "boxes.png"), annotated):
        raise OSError("Could not save annotated image")

    scores_text = ", ".join(f"{d['score']:.3f}" for d in detections)
    print(
        f"{image_path.name}: {len(detections)} detections\n"
        f"  Scores: {scores_text}\n"
        f"  Saved: {output_dir}"
    )


if __name__ == "__main__":
    main()
