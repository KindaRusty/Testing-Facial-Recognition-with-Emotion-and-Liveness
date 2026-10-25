"""Contracts between the four modules (see docs/03_QUY_UOC_VA_INTERFACE.md).

Every module implements one abstract class below. The pipeline (Member 4) only
talks to these classes, so real models and dummy models are interchangeable.
Pipeline order: detection -> liveness -> recognition -> emotion; faces judged
SPOOF stop after the liveness step.

Image conventions:
- Webcam frames are BGR uint8 (OpenCV native) and only the detector sees them.
- Every face crop passed between modules is RGB uint8, shape (FACE_SIZE, FACE_SIZE, 3).
  Each model resizes / converts to grayscale internally if it needs to.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

FACE_SIZE = 112
EMBEDDING_DIM = 512
EMOTION_LABELS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")


@dataclass
class DetectedFace:
    box: tuple[int, int, int, int]  # x, y, w, h in frame pixels
    face: np.ndarray  # (FACE_SIZE, FACE_SIZE, 3) uint8 RGB, aligned
    score: float  # detector confidence in [0, 1]


@dataclass
class LivenessResult:
    is_real: bool
    score: float  # probability that the face is real, in [0, 1]


@dataclass
class EmotionResult:
    label: str  # one of EMOTION_LABELS
    probs: np.ndarray  # (len(EMOTION_LABELS),) float32, sums to 1


class FaceDetector(ABC):
    """Member 1 (face detection & recognition)."""

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        ...


class FaceEmbedder(ABC):
    """Member 1 (face detection & recognition)."""

    @abstractmethod
    def embed(self, face: np.ndarray) -> np.ndarray:
        """Return an L2-normalised float32 vector of shape (EMBEDDING_DIM,)."""


class LivenessChecker(ABC):
    """Member 2 (liveness detection)."""

    @abstractmethod
    def check(self, face: np.ndarray) -> LivenessResult:
        ...


class EmotionClassifier(ABC):
    """Member 3 (emotion recognition)."""

    @abstractmethod
    def predict(self, face: np.ndarray) -> EmotionResult:
        ...
