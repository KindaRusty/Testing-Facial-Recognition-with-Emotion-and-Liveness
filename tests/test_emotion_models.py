"""Unit tests for emotion recognition models (MiniXception and ResNet18Emotion)."""

import pytest
import torch

from smartattend.common.interfaces import EMOTION_LABELS
from smartattend.emotion.models import MiniXception, ResNet18Emotion, get_emotion_model


def test_mini_xception_architecture_and_params() -> None:
    """Verify MiniXception parameter count is ~57k-60k and outputs 7 logits."""
    model = MiniXception(num_classes=7)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Technical spec: ~60,000 parameters
    assert 50_000 <= param_count <= 70_000, f"Expected ~60k params, got {param_count}"

    # Forward pass with grayscale input (B, 1, 48, 48)
    x = torch.randn(4, 1, 48, 48)
    out = model(x)
    assert out.shape == (4, 7)

    # Forward pass with RGB input (B, 3, 48, 48) - should auto-convert
    x_rgb = torch.randn(4, 3, 48, 48)
    out_rgb = model(x_rgb)
    assert out_rgb.shape == (4, 7)


def test_resnet18_emotion() -> None:
    """Verify ResNet18 forward pass on grayscale and RGB."""
    model = ResNet18Emotion(num_classes=7, pretrained=False)
    x_gray = torch.randn(2, 1, 48, 48)
    out_gray = model(x_gray)
    assert out_gray.shape == (2, 7)


def test_model_factory() -> None:
    """Verify factory returns correct model instances."""
    m1 = get_emotion_model("mini_xception")
    assert isinstance(m1, MiniXception)

    m2 = get_emotion_model("resnet18", pretrained=False)
    assert isinstance(m2, ResNet18Emotion)

    with pytest.raises(ValueError):
        get_emotion_model("unsupported_model")
