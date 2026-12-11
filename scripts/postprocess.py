"""Extract text regions following MMOCR v1.0.1 DBPostprocessor.

Reference: mmocr/models/textdet/postprocessors/db_postprocessor.py
"""

import numpy as np
import cv2

import pyclipper
from shapely.geometry import Polygon

def make_text_mask(probability, threshold=0.3):
    """Select pixels likely to belong to text.

    Args:
        probability: Float probability array shaped (height, width).
        threshold: Pixel cutoff, matching MMOCR's default mask threshold.

    Returns:
        Same-shaped uint8 array containing 0 for background and 255 for text.
    """
    return (probability > threshold).astype(np.uint8) * 255

def find_text_contours(mask):
    """Trace candidate text-region boundaries.

    Args:
        mask: Binary uint8 array shaped (height, width), containing 0/255.

    Returns:
        Sequence of contours, each containing boundary points shaped
        (number_of_points, 1, 2), in resized-image pixel coordinates.
    """
    contours, _ = cv2.findContours(
        mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    return contours

def approximate_contour(contour, epsilon_ratio=0.01):
    """Simplify a closed contour into polygon vertices.

    Args:
        contour: Boundary points shaped (number_of_points, 1, 2).
        epsilon_ratio: Simplification tolerance as a fraction of perimeter.

    Returns:
        Polygon vertices shaped (number_of_vertices, 2), in the
        same pixel coordinate system as the contour.
    """
    epsilon = epsilon_ratio * cv2.arcLength(contour, True)
    return cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)

def score_polygon(probability, points):
    """Calculate mean text probability inside a polygon.

    Args:
        probability: Float probability array shaped (height, width).
        points: Polygon vertices shaped (number_of_vertices, 2).

    Returns:
        Mean probability over pixels inside the polygon.
    """
    height, width = probability.shape
    x0, y0 = np.floor(points.min(axis=0)).astype(int)
    x1, y1 = np.ceil(points.max(axis=0)).astype(int)
    x0, x1 = np.clip([x0, x1], 0, width - 1)
    y0, y1 = np.clip([y0, y1], 0, height - 1)

    # Limit work to the bounding rectangle, but score only polygon pixels.
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    shifted = points - np.array([x0, y0])
    cv2.fillPoly(mask, [shifted.astype(np.int32)], 1)

    crop = probability[y0:y1 + 1, x0:x1 + 1]
    return float(cv2.mean(crop, mask)[0])


def expand_polygon(points, ratio=1.5):
    """Expand a candidate polygon using MMOCR's unclip formula.

    Args:
        points: Integer polygon vertices shaped (number_of_vertices, 2).
        ratio: Expansion factor matching MMOCR's default.

    Returns:
        Expanded float32 vertices shaped (number_of_vertices, 2),
        or None if expansion cannot produce one usable polygon.
    """
    polygon = Polygon(points)
    if polygon.area == 0 or polygon.length == 0:
        return None

    distance = polygon.area * ratio / polygon.length
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(
        points.tolist(),
        pyclipper.JT_ROUND,
        pyclipper.ET_CLOSEDPOLYGON,
    )
    paths = offset.Execute(distance)

    # Skip empty results or results split into multiple polygons.
    if len(paths) != 1:
        return None

    return np.asarray(paths[0], dtype=np.float32)

def fit_text_box(points, min_width=5):
    """Fit a rotated rectangle around an expanded text region.

    Args:
        points: Float32 polygon vertices shaped (number_of_vertices, 2).
        min_width: Minimum shorter side in resized-image pixels.

    Returns:
        Float32 corners shaped (4, 2), or None for a region too small.
    """
    rectangle = cv2.minAreaRect(points)
    if min(rectangle[1]) < min_width:
        return None
    return cv2.boxPoints(rectangle)


def extract_boxes(probability, meta, mask_thr=0.3, score_thr=0.3):
    """The upstream quad postprocessor: contour score, unclip, rotated rectangle."""
    mask = make_text_mask(probability, mask_thr)
    contours = find_text_contours(mask)
    detections = []
    for index, contour in enumerate(contours):
        if index > 3000:  # Preserve the upstream max_candidates convention.
            break
        points = approximate_contour(contour)
        if len(points) < 4:
            continue
        score = score_polygon(probability, points)
        if score < score_thr:
            continue
        expanded = expand_polygon(points)
        if expanded is None:
            continue
        quad = fit_text_box(expanded)
        if quad is None:
            continue
        quad /= np.asarray(meta["scale_xy"], dtype=np.float32)
        detections.append({"score": score, "quad": quad.tolist()})
    return detections, mask
