"""Unit tests for emotion recognition dataset utilities and label mapping."""

import numpy as np
import pytest
import torch
from PIL import Image

from smartattend.common.interfaces import EMOTION_LABELS
from smartattend.emotion.dataset import (
    IMAGEFOLDER_EMOTION_LABELS,
    IMAGEFOLDER_TO_CANONICAL,
    CANONICAL_TO_IMAGEFOLDER,
    compute_class_weights,
    get_emotion_transforms,
    remap_label_to_canonical,
    remap_label_to_imagefolder,
    remap_probs_to_canonical,
    remap_probs_to_imagefolder,
)


def test_label_mapping_bijection() -> None:
    """Ensure bijection between ImageFolder and Canonical EMOTION_LABELS."""
    assert len(EMOTION_LABELS) == 7
    assert len(IMAGEFOLDER_EMOTION_LABELS) == 7
    assert set(EMOTION_LABELS) == set(IMAGEFOLDER_EMOTION_LABELS)

    # Test roundtrip index mappings
    for imgf_idx in range(7):
        canon_idx = remap_label_to_canonical(imgf_idx)
        assert remap_label_to_imagefolder(canon_idx) == imgf_idx
        # Check matching label name
        assert IMAGEFOLDER_EMOTION_LABELS[imgf_idx] == EMOTION_LABELS[canon_idx]


def test_specific_label_indices() -> None:
    """Verify specific indices matching technical spec."""
    # In ImageFolder (alphabetical):
    # angry: 0, disgust: 1, fear: 2, happy: 3, neutral: 4, sad: 5, surprise: 6
    # In EMOTION_LABELS:
    # angry: 0, disgust: 1, fear: 2, happy: 3, sad: 4, surprise: 5, neutral: 6
    assert remap_label_to_canonical(0) == 0  # angry
    assert remap_label_to_canonical(1) == 1  # disgust
    assert remap_label_to_canonical(2) == 2  # fear
    assert remap_label_to_canonical(3) == 3  # happy
    assert remap_label_to_canonical(4) == 6  # neutral -> index 6
    assert remap_label_to_canonical(5) == 4  # sad -> index 4
    assert remap_label_to_canonical(6) == 5  # surprise -> index 5


def test_probability_remappings() -> None:
    """Ensure probability vector reordering maintains validity and label alignment."""
    # Mock probabilities in ImageFolder order
    # Suppose highest probability is at index 4 (which is 'neutral' in ImageFolder)
    probs_imgf = np.array([0.05, 0.05, 0.05, 0.05, 0.60, 0.10, 0.10], dtype=np.float32)

    probs_canon = remap_probs_to_canonical(probs_imgf)
    assert np.isclose(np.sum(probs_canon), 1.0)
    # In canonical order, 'neutral' is index 6
    assert np.argmax(probs_canon) == 6
    assert np.isclose(probs_canon[6], 0.60)

    # Roundtrip check
    restored = remap_probs_to_imagefolder(probs_canon)
    assert np.allclose(restored, probs_imgf)


def test_class_weights_calculation() -> None:
    """Ensure class weights inversely penalize class frequencies."""
    # Synthetic targets: 100 happy (3), 10 disgust (1), 50 others
    targets = [3] * 100 + [1] * 10 + [0] * 50 + [2] * 50 + [4] * 50 + [5] * 50 + [6] * 50
    weights = compute_class_weights(targets, num_classes=7)

    assert isinstance(weights, torch.Tensor)
    assert len(weights) == 7
    # Disgust (index 1) has rarest count -> must have highest weight
    assert torch.argmax(weights).item() == 1
    # Happy (index 3) has most count -> must have lowest weight
    assert torch.argmin(weights).item() == 3
    # Normalized weights mean should be ~1.0
    assert torch.isclose(torch.mean(weights), torch.tensor(1.0), atol=1e-4)


def test_emotion_transforms() -> None:
    """Check transform shapes on synthetic PIL image."""
    img = Image.new("L", (48, 48), color=128)

    train_tf = get_emotion_transforms(split="train", img_size=48)
    tensor_train = train_tf(img)
    assert tensor_train.shape == (1, 48, 48)

    val_tf = get_emotion_transforms(split="val", img_size=48)
    tensor_val = val_tf(img)
    assert tensor_val.shape == (1, 48, 48)
