import random

import numpy as np
import pytest
from PIL import Image

from smartattend.recognition.dataset import build_train_transform
from smartattend.recognition.masks import RandomMask, apply_mask


def test_random_mask_probability_zero_preserves_image():
    image = Image.new("RGB", (64, 64), (220, 180, 150))

    assert RandomMask(0)(image) is image


def test_random_mask_probability_one_covers_lower_face_only():
    image = Image.new("RGB", (64, 64), (220, 180, 150))

    masked = RandomMask(1)(image)

    assert masked.getpixel((32, 12)) == image.getpixel((32, 12))
    assert masked.getpixel((32, 52)) != image.getpixel((32, 52))


def test_mask_is_reproducible_with_seeded_rng():
    image = Image.new("RGB", (64, 64), (220, 180, 150))

    first = np.asarray(apply_mask(image, random.Random(17)))
    second = np.asarray(apply_mask(image, random.Random(17)))

    assert np.array_equal(first, second)


@pytest.mark.parametrize("probability", [-0.01, 1.01, float("nan")])
def test_random_mask_rejects_probability_outside_unit_interval(probability):
    with pytest.raises(ValueError, match="between 0 and 1"):
        RandomMask(probability)


def test_train_transform_rejects_invalid_mask_probability():
    with pytest.raises(ValueError, match="mask_prob must be between 0 and 1"):
        build_train_transform(64, mask_prob=-0.1)


def test_train_transform_applies_mask_before_image_augmentation():
    transform = build_train_transform(64, mask_prob=0.5)

    assert isinstance(transform.transforms[0], RandomMask)
