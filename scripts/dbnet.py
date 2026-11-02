"""Inference adapter for the pretrained MMOCR DBNet / ResNet-18 checkpoint.

Reference architecture and inference behavior:
- MMOCR v1.0.1: configs/textdet/dbnet/_base_dbnet_resnet18_fpnc.py
- MMDetection v3.1.0: mmdet/models/backbones/resnet.py

Local adaptation: use TorchVision's ResNet-18 backbone and expose its four
stage outputs. Numerical agreement with the official implementation must
be checked separately.
"""

from torch import nn
from torchvision.models import resnet18


class DBNet(nn.Module):
    """Inference adapter for the pretrained DBNet architecture."""

    def __init__(self):
        """Construct the backbone without loading weights."""
        super().__init__()

        # The DBNet checkpoint will supply weights, not TorchVision's ImageNet model.
        self.backbone = resnet18(weights=None)

        # Detection needs spatial features rather than a classification vector.
        del self.backbone.avgpool
        del self.backbone.fc

    def forward(self, x):
        """Extract features at four spatial resolutions.

        Args:
            x: Input tensor with shape (batch, 3, height, width).

        Returns:
            List of feature maps from ResNet stages 1 through 4.
        """
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))

        features = []
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            x = layer(x)
            features.append(x)

        return features