import numpy as np
from PIL import Image

from smartattend.recognition.evaluate_masked import MaskedEvalTransform


def _face(red: int) -> Image.Image:
    return Image.new("RGB", (64, 64), (red, 180, 150))


def test_same_image_gets_the_same_mask_every_time():
    transform = MaskedEvalTransform(64, seed=7)

    assert np.array_equal(transform(_face(200)).numpy(), transform(_face(200)).numpy())


def test_different_images_get_different_masks():
    transform = MaskedEvalTransform(64, seed=7)

    # Pixel (x=32, y=52) is inside the mask, so its value comes only from the mask colour.
    centres = {tuple(transform(_face(r))[:, 52, 32].tolist()) for r in range(100, 140, 2)}

    assert len(centres) > 1


def test_seed_changes_the_masks():
    image = _face(200)

    first = MaskedEvalTransform(64, seed=7)(image).numpy()
    other = MaskedEvalTransform(64, seed=8)(image).numpy()

    assert not np.array_equal(first, other)