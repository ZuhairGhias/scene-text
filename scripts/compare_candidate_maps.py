"""Compare paired DBNet maps and, when supplied, labeled detections.

Manifest JSON: {"cases": [{"id": "scene-1", "fp32": "a.f32",
"candidate": "b.f32", "metadata": {"original_hw": [H,W],
"resized_hw": [H,W], "scale_xy": [sx,sy]}, "gt": [{"quad": [[x,y],...],
"ignored": false}]}]}. Paths are relative to the manifest. Omit gt only for
an explicitly unlabeled diagnostic; labeled evaluation then remains unavailable.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from mmeval import HmeanIoU
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

from postprocess import (approximate_contour, expand_polygon, find_text_contours,
                         fit_text_box, make_text_mask, score_polygon)


def load_map(path, height, width):
    """Load a raw little-endian APK map or NPY map with the declared shape."""
    path = Path(path)
    if path.suffix == ".f32":
        probability = np.fromfile(path, dtype="<f4")
        if probability.size != height * width:
            raise ValueError(f"Wrong map length: {path}")
        probability = probability.reshape(height, width)
    elif path.suffix == ".npy":
        probability = np.load(path, allow_pickle=False)
        if probability.shape == (1, height, width):
            probability = probability[0]
    else:
        raise ValueError("Map must be .f32 or .npy")
    if probability.shape != (height, width) or probability.dtype != np.float32:
        raise ValueError(f"Wrong map shape/dtype: {path}")
    if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise ValueError(f"Invalid probability values: {path}")
    return probability


def detect_regions(probability, metadata):
    """Apply the repository's MMOCR-style DBNet contour and quad rules."""
    height, width = metadata["resized_hw"]
    if probability.ndim != 2 or height > probability.shape[0] or width > probability.shape[1]:
        raise ValueError("Map and resized image dimensions disagree")
    scale = np.asarray(metadata["scale_xy"], dtype=np.float32)
    original_height, original_width = metadata["original_hw"]
    if (scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0)
            or original_height < 1 or original_width < 1
            or not np.allclose(scale, [width / original_width, height / original_height], rtol=1e-6)):
        raise ValueError("Invalid image scale")
    regions = []
    for contour in find_text_contours(make_text_mask(probability)[:height, :width]):
        points = approximate_contour(contour)
        if len(points) < 4:
            continue
        score = score_polygon(probability, points)
        if score < 0.3:
            continue
        expanded = expand_polygon(points)
        if expanded is None:
            continue
        box = fit_text_box(expanded)
        if box is not None:
            regions.append({"quad": (box / scale).tolist(), "score": score})
    return regions


def compare_maps(reference, candidate, metadata):
    """Return pixel and order-independent region differences for paired maps."""
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError("Paired maps must have the same 2D shape")
    if (not np.isfinite(reference).all() or not np.isfinite(candidate).all()
            or reference.min() < 0 or candidate.min() < 0
            or reference.max() > 1 or candidate.max() > 1):
        raise ValueError("Maps must contain finite probabilities in [0,1]")
    first, second = detect_regions(reference, metadata), detect_regions(candidate, metadata)
    result = {"max_absolute_difference": float(np.max(np.abs(reference - candidate))),
              "threshold_pixel_changes": int(np.count_nonzero((reference > 0.3) != (candidate > 0.3))),
              "reference_regions": len(first), "candidate_regions": len(second),
              "minimum_matched_box_iou": None, "maximum_matched_score_change": None,
              "matched_boxes": []}
    if first and second:
        ious = np.empty((len(first), len(second)), dtype=np.float64)
        for i, a in enumerate(first):
            pa = Polygon(a["quad"])
            for j, b in enumerate(second):
                pb = Polygon(b["quad"])
                ious[i, j] = pa.intersection(pb).area / pa.union(pb).area
        rows, cols = linear_sum_assignment(-ious)
        result["minimum_matched_box_iou"] = float(ious[rows, cols].min())
        result["maximum_matched_score_change"] = float(max(
            abs(first[i]["score"] - second[j]["score"]) for i, j in zip(rows, cols)))
        result["matched_boxes"] = [{"reference_index": int(i), "candidate_index": int(j),
                                    "iou": float(ious[i, j]),
                                    "reference_score": first[i]["score"],
                                    "candidate_score": second[j]["score"],
                                    "reference_quad": first[i]["quad"],
                                    "candidate_quad": second[j]["quad"]}
                                   for i, j in sorted(zip(rows, cols))]
    return result


def evaluate_labeled(cases, score_threshold=0.5):
    """Compute paired polygon P/R/F1 at one fixed score threshold."""
    if not 0 <= score_threshold <= 1 or not np.isfinite(score_threshold):
        raise ValueError("Invalid score threshold")
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Cases must have unique IDs")
    if any("gt" not in case for case in cases):
        raise ValueError("Every case needs ground truth for labeled evaluation")
    if not any(not item["ignored"] for case in cases for item in case["gt"]):
        raise ValueError("No non-ignored ground-truth text")
    scores = {}
    for variant in ("reference", "candidate"):
        metric = HmeanIoU(strategy="vanilla", match_iou_thr=0.5, ignore_precision_thr=0.5)
        metric.pred_score_thrs = np.array([score_threshold])
        for case in cases:
            detections = detect_regions(case[variant], case["metadata"])
            metric.add([[np.asarray(d["quad"]).reshape(-1) for d in detections]],
                       [[d["score"] for d in detections]],
                       [[np.asarray(g["quad"]).reshape(-1) for g in case["gt"]]],
                       [[bool(g["ignored"]) for g in case["gt"]]])
        scores[variant] = dict(metric.compute()[score_threshold])
    return {"images": len(cases), "score_threshold": score_threshold,
            "reference": scores["reference"], "candidate": scores["candidate"],
            "precision_drop": scores["reference"]["precision"] - scores["candidate"]["precision"],
            "recall_drop": scores["reference"]["recall"] - scores["candidate"]["recall"],
            "f1_drop": scores["reference"]["hmean"] - scores["candidate"]["hmean"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    data = json.loads(args.manifest.read_text())
    rows, report = [], []
    for item in data["cases"]:
        metadata = item["metadata"]
        height, width = metadata["input_shape"][-2:]
        reference = load_map(args.manifest.parent / item["fp32"], height, width)
        candidate = load_map(args.manifest.parent / item["candidate"], height, width)
        rows.append({"id": item["id"], "reference": reference, "candidate": candidate,
                     "metadata": metadata, **({"gt": item["gt"]} if "gt" in item else {})})
        report.append({"id": item["id"], **compare_maps(reference, candidate, metadata)})
    result = {"cases": report, "labeled_quality": None}
    if rows and all("gt" in row for row in rows):
        result["labeled_quality"] = evaluate_labeled(rows, args.score_threshold)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
