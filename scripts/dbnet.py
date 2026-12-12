"""Inference adapter for the pretrained MMOCR DBNet / ResNet-18 checkpoint.

Reference architecture and inference behavior:
- MMOCR v1.0.1: configs/textdet/dbnet/_base_dbnet_resnet18_fpnc.py
- MMDetection v3.1.0: mmdet/models/backbones/resnet.py
- MMOCR v1.0.1: mmocr/models/textdet/necks/fpn_cat.py
- MMOCR v1.0.1: mmocr/models/textdet/heads/db_head.py

Local adaptation: use TorchVision's ResNet-18 backbone and expose its four
stage outputs. Numerical agreement with the official implementation must
be checked separately.
"""

import torch
from torch import nn
from torchvision.models import resnet18
import torch.nn.functional as F


class ConvOnly(nn.Module):
    """Match the convolution-only modules used by MMOCR's FPNC neck."""

    def __init__(self, in_channels, out_channels, kernel_size):
        """Construct a convolution without normalization or activation.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
            kernel_size: Odd filter size: 1 for projection, 3 for smoothing.
        """
        super().__init__()

        # Keep the 'conv' name to match checkpoint keys ending in .conv.weight.
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

    def forward(self, x):
        """Apply the convolution.

        Args:
            x: Tensor shaped (batch, in_channels, height, width).

        Returns:
            Tensor shaped (batch, out_channels, height, width).
        """
        return self.conv(x)


class FPNC(nn.Module):
    """Combine backbone features using MMOCR's FPNC architecture."""

    def __init__(self):
        """Construct lateral projections and smoothing convolutions."""
        super().__init__()

        # Equal channel counts allow features to be added during fusion.
        self.lateral_convs = nn.ModuleList(
            ConvOnly(channels, 256, 1) for channels in (64, 128, 256, 512)
        )
        # Each fused level contributes 64 channels to the final concatenation.
        self.smooth_convs = nn.ModuleList(ConvOnly(256, 64, 3) for _ in range(4))

    def forward(self, inputs):
        """Project and fuse features from coarse to fine resolutions.

        Args:
            inputs: Four backbone tensors, ordered from finest to
                coarsest resolution, with 64/128/256/512 channels.

        Returns:
            Tensor shaped (batch, 256, height, width), using the
            spatial resolution of the finest backbone feature map.
        """
        laterals = [
            layer(feature) for layer, feature in zip(self.lateral_convs, inputs)
        ]

        # Each finer map receives the accumulated coarser features.
        for index in range(len(laterals) - 1, 0, -1):
            laterals[index - 1] = laterals[index - 1] + F.interpolate(
                laterals[index],
                size=laterals[index - 1].shape[2:],
                mode="nearest",
            )

        outputs = [
            layer(feature) for layer, feature in zip(self.smooth_convs, laterals)
        ]

        # Align spatial sizes before joining the four 64-channel maps.
        target_size = outputs[0].shape[2:]
        outputs = [
            F.interpolate(feature, size=target_size, mode="nearest")
            for feature in outputs
        ]
        return torch.cat(outputs, dim=1)


class DBHead(nn.Module):
    """Implement MMOCR's DBNet probability-map prediction path."""

    def __init__(self):
        """Construct the prediction layers without loading weights."""
        super().__init__()

        # Preserve upstream names and ordering for checkpoint compatibility.
        self.binarize = nn.Sequential(
            nn.Conv2d(256, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, 2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 1, 2, stride=2),
        )

    def forward(self, x):
        """Convert fused features into text probabilities.

        Args:
            x: Tensor shaped (batch, 256, height, width).

        Returns:
            Probabilities shaped (batch, 4*height, 4*width).
        """
        logits = self.binarize(x).squeeze(1)
        return logits.sigmoid()


class DBNet(nn.Module):
    """Inference adapter for the pretrained DBNet architecture."""

    def __init__(self):
        """Construct the backbone, neck, and head without loading weights."""
        super().__init__()

        # The DBNet checkpoint will supply weights, not TorchVision's ImageNet model.
        self.backbone = resnet18(weights=None)
        self.neck = FPNC()
        self.det_head = DBHead()

        # Detection needs spatial features rather than a classification vector.
        del self.backbone.avgpool
        del self.backbone.fc

    def profile_blocks(self):
        """Report disjoint blocks so parent and child times never overlap."""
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

    def forward(self, x):
        """Produce a text probability map.

        Args:
            x: Tensor shaped (batch, 3, height, width), with spatial
                dimensions padded to multiples of 32.

        Returns:
            Probabilities shaped (batch, height, width).
        """
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))

        features = []
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            x = layer(x)
            features.append(x)

        return self.det_head(self.neck(features))


def read_checkpoint(path):
    """Read the official checkpoint verified by our downloader.

    Args:
        path: Path to the verified MMOCR checkpoint.

    Returns:
        Dictionary mapping parameter and buffer names to CPU tensors.
    """
    # MMEngine metadata requires weights_only=False.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint["state_dict"]


def load_model(path):
    """Load pretrained DBNet weights for CPU inference.

    Args:
        path: Path to the official checkpoint verified by our downloader.

    Returns:
        Pretrained DBNet model in evaluation mode.

    Raises:
        RuntimeError: If inference weights do not match the model.
    """
    state = read_checkpoint(path)

    # Our preprocessing module already applies these constants.
    state.pop("data_preprocessor.mean")
    state.pop("data_preprocessor.std")

    # The threshold branch is only used during training.
    inference_state = {
        name: value
        for name, value in state.items()
        if not name.startswith("det_head.threshold.")
    }

    model = DBNet()
    model.load_state_dict(inference_state, strict=True)
    model.eval()
    return model
