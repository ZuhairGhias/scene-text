"""CRAFT pilot preprocessing, including the padded region used by the reference."""
import cv2
import numpy as np


def prepare_image(path):
    image = cv2.imread(str(path))[:, :, ::-1]
    height, width = image.shape[:2]
    scale = min(160 / width, 96 / height)
    resized_height, resized_width = round(height * scale), round(width * scale)
    canvas = np.zeros((96, 160, 3), dtype=np.uint8)
    canvas[:resized_height, :resized_width] = cv2.resize(image, (resized_width, resized_height))
    normalized = (canvas / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor, (height, width, resized_height, resized_width)
