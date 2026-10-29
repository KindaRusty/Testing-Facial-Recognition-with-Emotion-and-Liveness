"""Neural network architectures for Emotion Recognition on FER-2013.

Provides:
- MiniXception: lightweight Depthwise Separable CNN (~57k-60k params) trained from scratch.
- ResNet18Emotion: fine-tuned ResNet-18 with adapted stem and classification head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from smartattend.common.interfaces import EMOTION_LABELS


class DepthwiseSeparableConv2d(nn.Module):
    """Depthwise separable convolution (depthwise 3x3 conv followed by pointwise 1x1 conv)."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = False) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=1,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class MiniXceptionBlock(nn.Module):
    """Residual block with separable convolutions and max-pooling downsampling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        # Shortcut branch (1x1 conv with stride 2 for spatial downsampling)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        # Residual branch
        self.conv1 = DepthwiseSeparableConv2d(in_channels, out_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = DepthwiseSeparableConv2d(out_channels, out_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.pool(x)

        return x + res


class MiniXception(nn.Module):
    """Mini-Xception architecture for real-time facial emotion recognition.

    Reference: Arriaga et al. (2017) "Real-time Convolutional Neural Networks
    for Emotion and Gender Classification".
    Input: (B, 1, 48, 48) grayscale image.
    Parameters: ~57,000 (~60k) parameters trained from scratch.
    """

    def __init__(self, num_classes: int = len(EMOTION_LABELS)) -> None:
        super().__init__()
        # Entry flow
        self.entry = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )

        # 4 Residual blocks downsampling: 48 -> 24 -> 12 -> 6 -> 3
        self.block1 = MiniXceptionBlock(8, 16)
        self.block2 = MiniXceptionBlock(16, 32)
        self.block3 = MiniXceptionBlock(32, 64)
        self.block4 = MiniXceptionBlock(64, 128)

        # Exit flow
        self.exit = nn.Sequential(
            nn.Conv2d(128, num_classes, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # If input has 3 channels (RGB), convert to grayscale
        if x.dim() == 4 and x.size(1) == 3:
            # Grayscale luminosity formula: 0.2989 R + 0.5870 G + 0.1140 B
            x = 0.2989 * x[:, 0:1, :, :] + 0.5870 * x[:, 1:2, :, :] + 0.1140 * x[:, 2:3, :, :]

        x = self.entry(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.exit(x)
        return torch.flatten(x, 1)


class ResNet18Emotion(nn.Module):
    """Fine-tuned ResNet-18 adapted for 7-class emotion classification.

    Accepts (B, 1, H, W) or (B, 3, H, W). If 1 channel, repeats to 3 channels.
    """

    def __init__(
        self,
        num_classes: int = len(EMOTION_LABELS),
        pretrained: bool = True,
        dropout_p: float = 0.2,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        # Retain feature extractor
        self.features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
            backbone.avgpool,
        )
        in_features = backbone.fc.in_features
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # If 1 channel, repeat to 3 channels for standard ResNet
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def get_emotion_model(
    model_name: str = "mini_xception",
    num_classes: int = len(EMOTION_LABELS),
    pretrained: bool = True,
) -> nn.Module:
    """Factory function for emotion recognition models."""
    name = model_name.lower().replace("-", "_")
    if name == "mini_xception":
        return MiniXception(num_classes=num_classes)
    elif name in ("resnet18", "resnet_18"):
        return ResNet18Emotion(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model name '{model_name}'. Choose 'mini_xception' or 'resnet18'.")
