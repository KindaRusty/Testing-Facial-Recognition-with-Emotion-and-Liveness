"""Placeholder models that satisfy the interfaces before real weights exist.

Member 4 builds and tests the whole pipeline against these in weeks 1-2, so
integration problems surface early instead of in the last week.
Switch with `app.use_dummy_models` in configs/config.yaml.
"""

from __future__ import annotations

import numpy as np

from .interfaces import (
    EMBEDDING_DIM,
    EMOTION_LABELS,
    EmotionClassifier,
    EmotionResult,
    FaceEmbedder,
    LivenessChecker,
    LivenessResult,
)
from .metrics import l2_normalize


class DummyEmbedder(FaceEmbedder):
    """Fixed random projection of a 16x16 grayscale thumbnail.

    Not a real face model, but the same face under similar conditions maps to
    nearby vectors, which is enough to exercise registration and matching.
    """

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self._proj = rng.standard_normal((16 * 16, EMBEDDING_DIM)).astype(np.float32)

    def embed(self, face: np.ndarray) -> np.ndarray:
        gray = face.astype(np.float32).mean(axis=2)
        h, w = gray.shape
        thumb = gray[: h - h % 16, : w - w % 16].reshape(16, h // 16, 16, w // 16).mean(axis=(1, 3))
        thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
        return l2_normalize(thumb.reshape(-1) @ self._proj).astype(np.float32)


class DummyLiveness(LivenessChecker):
    def check(self, face: np.ndarray) -> LivenessResult:
        return LivenessResult(is_real=True, score=0.99)


class DummyEmotion(EmotionClassifier):
    def predict(self, face: np.ndarray) -> EmotionResult:
        probs = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
        probs[EMOTION_LABELS.index("neutral")] = 1.0
        return EmotionResult(label="neutral", probs=probs)
