"""Synthetic face masks for masked-face recognition (Member 1, issue #16 scenario A).

Draws a fixed lower-face polygon on an aligned crop (no Face Mesh needed, so it also
works on small images). The polygon is in relative coordinates, so any image size works.

    from smartattend.recognition.masks import RandomMask, apply_mask
    RandomMask(p=0.5)      # training transform: PIL image in, PIL image out
    apply_mask(img)        # always mask one PIL image
"""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

# (x, y) as a fraction of width / height: from under the eyes down to the chin.
MASK_POLY = (
    (0.10, 0.58), (0.30, 0.50), (0.50, 0.54), (0.70, 0.50), (0.90, 0.58),
    (0.88, 0.80), (0.70, 0.97), (0.50, 1.00), (0.30, 0.97), (0.12, 0.80),
)

# RGB colours of common surgical / cloth masks.
MASK_COLORS = (
    (170, 215, 235),  # light blue
    (245, 245, 245),  # white
    (60, 60, 60),     # black
    (170, 170, 170),  # grey
    (120, 190, 150),  # green
)


def apply_mask(img: Image.Image, rng: random.Random | None = None, jitter: float = 0.03) -> Image.Image:
    """Return a copy of img with a synthetic mask over the lower face."""
    if not isinstance(img, Image.Image):
        raise TypeError(f"img must be a PIL image, got {type(img).__name__}")
    rng = rng or random
    img = img.convert("RGB")
    w, h = img.size
    pts = [
        ((x + rng.uniform(-jitter, jitter)) * w, (y + rng.uniform(-jitter, jitter)) * h)
        for x, y in MASK_POLY
    ]
    color = rng.choice(MASK_COLORS)
    out = img.copy()
    ImageDraw.Draw(out).polygon(pts, fill=color, outline=tuple(int(c * 0.8) for c in color))
    return out


class RandomMask:
    """Training transform: mask the image with probability p (default 0.5).

    Put it FIRST in the transform list, while the image is still a PIL image
    (before ToTensor / Normalize).
    """

    def __init__(self, p: float = 0.5):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be between 0 and 1, got {p}")
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if not isinstance(img, Image.Image):
            raise TypeError(f"img must be a PIL image, got {type(img).__name__}")
        return apply_mask(img) if random.random() < self.p else img

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(p={self.p})"