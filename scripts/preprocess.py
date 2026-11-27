"""Prepare images for the pretrained MMOCR DBNet / ResNet-18 detector.

Match the checkpoint's test preprocessing so baseline comparisons use the same
input convention. Resizing, normalization, and tensor conversion are separate
steps; padding and coordinate metadata will be added next.

Reference: MMOCR v1.0.1 configs/textdet/dbnet/_base_dbnet_resnet18_fpnc.py
https://github.com/open-mmlab/mmocr/blob/v1.0.1/configs/textdet/dbnet/_base_dbnet_resnet18_fpnc.py
"""

import cv2

import numpy as np
import torch
import torch.nn.functional as F

# Checkpoint RGB mean/std use 0-255 pixel units; do not also divide pixels by 255.
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

# Match the checkpoint's evaluation resize limits.
MAX_LONG = 1333
MAX_SHORT = 736


def resize_image(image, max_long=MAX_LONG, max_short=MAX_SHORT):
    """Resize without stretching, matching the checkpoint's evaluation limits.

    Args:
        image: Image array with height and width as its first two dimensions.
        max_long: Maximum output long-side length in pixels.
        max_short: Maximum output short-side length in pixels.

    Returns:
        Bilinearly resized image, preserving channel order and dtype.
        Small images may be enlarged, matching the reference resize policy.
    """
    height, width = image.shape[:2]
    scale = min(
        max_long / max(height, width),
        max_short / min(height, width),
    )
    new_width = max(1, int(width * scale + 0.5))
    new_height = max(1, int(height * scale + 0.5))

    return cv2.resize(
        image, (new_width, new_height),
        interpolation=cv2.INTER_LINEAR,
    )


def image_to_tensor(bgr):
    """Convert BGR pixels to a normalized, batched RGB tensor.

    Args:
        bgr: Resized uint8 image with shape (height, width, 3), in BGR order.

    Returns:
        CPU float32 tensor with shape (1, 3, height, width).
        Spatial dimensions are unchanged; padding is a separate step.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    normalized = (rgb - MEAN) / STD
    chw = np.ascontiguousarray(normalized.transpose(2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)


def prepare_image(bgr, max_long=MAX_LONG, max_short=MAX_SHORT):
    """Resize, normalize, and pad an image for DBNet inference.

    Args:
        bgr: Original uint8 image with shape (height, width, 3).
        max_long: Maximum resized long-side length.
        max_short: Maximum resized short-side length.

    Returns:
        Batched float32 tensor and metadata for restoring original coordinates.
    """
    original_height, original_width = bgr.shape[:2]
    resized = resize_image(bgr, max_long, max_short)
    height, width = resized.shape[:2]
    tensor = image_to_tensor(resized)

    # Match the checkpoint's divisor-32 padding, after normalization.
    pad_height = (-height) % 32
    pad_width = (-width) % 32

    # Padding order: left, right, top, bottom. Preserve the image's origin.
    tensor = F.pad(tensor, (0, pad_width, 0, pad_height), value=0)

    return tensor, {
        "original_hw": [original_height, original_width],
        "resized_hw": [height, width],
        "input_shape": list(tensor.shape),
        "scale_xy": [width / original_width, height / original_height],
    }