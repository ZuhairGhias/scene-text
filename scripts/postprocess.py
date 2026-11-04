"""Extract text regions following MMOCR v1.0.1 DBPostprocessor.

Reference: mmocr/models/textdet/postprocessors/db_postprocessor.py
"""

import numpy as np
import cv2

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
