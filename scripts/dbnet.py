# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from MMOCR v1.0.1: FPNC, DBHead, DBPostprocessor and inference config.
# Changes: inference-only PyTorch adapter, strict weight loading, asset checks,
# portable image processing, and named blocks for profiling.
# Upstream license: third_party/MMOCR_LICENSE. Backbone uses TorchVision ResNet.
"""Pretrained MMOCR DBNet/ResNet-18, without training or framework registries."""

from pathlib import Path
import hashlib
import math
import urllib.request

import cv2
import numpy as np
import pyclipper
from shapely.geometry import Polygon
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
MODEL_URL = (
    "https://download.openmmlab.com/mmocr/textdet/dbnet/"
    "dbnet_resnet18_fpnc_1200e_icdar2015/"
    "dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth"
)
MODEL_HASH = "7c0e94f2f52e014fa423f489e059640e10f765f3c34f38b80454d7b850174cfb"
MODEL_PATH = ROOT / "models" / Path(MODEL_URL).name
IMAGE_URL = (
    "https://raw.githubusercontent.com/open-mmlab/mmocr/v1.0.1/"
    "demo/demo_text_det.jpg"
)
IMAGE_BLOB_SHA = "320e8d424847c5121b99927c7068201946e118e0"
IMAGE_PATH = ROOT / "data" / "demo_text_det.jpg"
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, path):
    """Explicit asset setup; existing assets are never overwritten."""
    path = Path(path)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    print(f"Downloading {path.name}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            with partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        partial.rename(path)
    finally:
        partial.unlink(missing_ok=True)


def fetch_assets():
    download(MODEL_URL, MODEL_PATH)
    check_checkpoint(MODEL_PATH)
    download(IMAGE_URL, IMAGE_PATH)
    content = IMAGE_PATH.read_bytes()
    blob_hash = hashlib.sha1(
        f"blob {len(content)}".encode() + b"\0" + content
    ).hexdigest()
    if blob_hash != IMAGE_BLOB_SHA:
        raise ValueError("Demo image differs from the pinned upstream Git blob.")
    return MODEL_PATH, IMAGE_PATH


def check_checkpoint(path):
    digest = sha256(path)
    if digest != MODEL_HASH:
        raise ValueError(f"Checkpoint hash mismatch: {digest}")
    return digest


class ConvOnly(nn.Module):
    """Matches the weight names of an upstream ConvModule with no BN/activation."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False,
        )

    def forward(self, x):
        return self.conv(x)


class FPNC(nn.Module):
    """The checkpoint's four-scale feature fusion, preserving concatenation order."""

    def __init__(self):
        super().__init__()
        self.lateral_convs = nn.ModuleList(
            ConvOnly(channels, 256, 1) for channels in (64, 128, 256, 512)
        )
        self.smooth_convs = nn.ModuleList(ConvOnly(256, 64, 3) for _ in range(4))

    def forward(self, inputs):
        laterals = [layer(x) for layer, x in zip(self.lateral_convs, inputs)]
        for index in range(3, 0, -1):
            laterals[index - 1] = laterals[index - 1] + F.interpolate(
                laterals[index], size=laterals[index - 1].shape[2:], mode="nearest"
            )
        outputs = [layer(x) for layer, x in zip(self.smooth_convs, laterals)]
        return torch.cat([
            F.interpolate(x, size=outputs[0].shape[2:], mode="nearest")
            for x in outputs
        ], dim=1)


class DBHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.binarize = nn.Sequential(
            nn.Conv2d(256, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, 2, stride=2),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 1, 2, stride=2),
        )

    def forward(self, x):
        return self.binarize(x).squeeze(1).sigmoid()


class DBNet(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=None)
        del backbone.fc
        del backbone.avgpool
        self.backbone = backbone
        self.neck = FPNC()
        self.det_head = DBHead()

    def forward(self, x):
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        features = []
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            x = layer(x)
            features.append(x)
        return self.det_head(self.neck(features))

    def profile_blocks(self):
        # Disjoint modules: parent/child inclusive timings are not summed.
        return {
            "stem.conv": self.backbone.conv1,
            "stem.bn": self.backbone.bn1,
            "stem.relu": self.backbone.relu,
            "stem.pool": self.backbone.maxpool,
            "backbone.layer1": self.backbone.layer1,
            "backbone.layer2": self.backbone.layer2,
            "backbone.layer3": self.backbone.layer3,
            "backbone.layer4": self.backbone.layer4,
            "neck": self.neck,
            "head": self.det_head,
        }


def load_model(path=MODEL_PATH):
    check_checkpoint(path)
    # The exact-hash-verified upstream checkpoint contains mmengine log metadata.
    # This loader accepts only the pinned official artifact, never arbitrary weights.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"].copy()
    for name, expected in (("mean", MEAN), ("std", STD)):
        actual = state.pop("data_preprocessor." + name).flatten()
        torch.testing.assert_close(actual, torch.from_numpy(expected), rtol=0, atol=0)
    # The upstream head computes this branch only in loss/both (training) modes.
    ignored = {key for key in state if key.startswith("det_head.threshold.")}
    inference_state = {key: value for key, value in state.items() if key not in ignored}
    model = DBNet()
    model.load_state_dict(inference_state, strict=True)
    model.eval()
    return model, {
        "checkpoint_sha256": sha256(path),
        "loaded_tensors": len(inference_state),
        "excluded_training_branch_tensors": len(ignored),
    }


def prepare_image(bgr, max_long=1333, max_short=736):
    """MMOCR Resize(1333,736), RGB normalization, then normalized-zero padding."""
    height, width = bgr.shape[:2]
    scale = min(max_long / max(height, width), max_short / min(height, width))
    new_width = max(1, int(width * scale + 0.5))
    new_height = max(1, int(height * scale + 0.5))
    resized = cv2.resize(bgr, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    normalized = np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1))
    tensor = torch.from_numpy(normalized).unsqueeze(0)
    pad_height = math.ceil(new_height / 32) * 32 - new_height
    pad_width = math.ceil(new_width / 32) * 32 - new_width
    tensor = F.pad(tensor, (0, pad_width, 0, pad_height), value=0)
    return tensor, {
        "original_hw": [height, width],
        "resized_hw": [new_height, new_width],
        "input_shape": list(tensor.shape),
        "scale_xy": [new_width / width, new_height / height],
    }


def box_score(probability, points):
    height, width = probability.shape
    x0, y0 = np.floor(points.min(axis=0)).astype(int)
    x1, y1 = np.ceil(points.max(axis=0)).astype(int)
    x0, x1 = np.clip([x0, x1], 0, width - 1)
    y0, y1 = np.clip([y0, y1], 0, height - 1)
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    shifted = points - np.array([x0, y0])
    cv2.fillPoly(mask, shifted.reshape(1, -1, 2).astype(np.int32), 1)
    return float(cv2.mean(probability[y0:y1 + 1, x0:x1 + 1], mask)[0])


def extract_boxes(probability, meta, mask_thr=0.3, score_thr=0.3):
    """The upstream quad postprocessor: contour score, unclip, rotated rectangle."""
    mask = (probability > mask_thr).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for index, contour in enumerate(contours):
        if index > 3000:  # Preserve the upstream max_candidates convention.
            break
        points = cv2.approxPolyDP(
            contour, 0.01 * cv2.arcLength(contour, True), True
        ).reshape(-1, 2)
        if len(points) < 4:
            continue
        score = box_score(probability, points)
        if score < score_thr:
            continue
        polygon = Polygon(points)
        if polygon.length == 0 or polygon.area == 0:
            continue
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(points.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        paths = offset.Execute(polygon.area * 1.5 / polygon.length)
        if len(paths) != 1:
            continue
        rect = cv2.minAreaRect(np.asarray(paths[0], dtype=np.float32))
        if min(rect[1]) < 5:
            continue
        quad = cv2.boxPoints(rect)
        quad /= np.asarray(meta["scale_xy"], dtype=np.float32)
        detections.append({"score": score, "quad": quad.tolist()})
    return detections, mask
