"""Extract text regions following MMOCR v1.0.1 DBPostprocessor.

Reference: mmocr/models/textdet/postprocessors/db_postprocessor.py
"""

import numpy as np


def make_text_mask(probability, threshold=0.3):
    """Select pixels likely to belong to text.

    Args:
        probability: Float probability array shaped (height, width).
        threshold: Pixel cutoff, matching MMOCR's default mask threshold.

    Returns:
        Same-shaped uint8 array containing 0 for background and 255 for text.
    """
    return (probability > threshold).astype(np.uint8) * 255