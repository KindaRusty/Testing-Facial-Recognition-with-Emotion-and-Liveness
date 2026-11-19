"""Unit and regression tests for Emotion Module (TV3) Tier 1 Improvements.

Covers:
1. Neutral Gating prior (threshold margin vs sad/angry)
2. Center-crop ratio calibration
3. Pipeline per-track EMA probability smoothing and track cleanup
"""

from __future__ import annotations

from unittest.mock import MagicMock
import numpy as np
import pytest

from smartattend.app.gallery import InMemoryGallery
from smartattend.app.pipeline import Pipeline
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness
from smartattend.common.interfaces import (
    EMOTION_LABELS,
    EmotionClassifier,
    EmotionResult,
    FACE_SIZE,
    DetectedFace,
    LivenessResult,
)
from smartattend.emotion.inference import apply_neutral_gate, ema_smooth


def test_apply_neutral_gate_sad_fallback():
    """Sad with margin < 0.12 over Neutral should fall back to Neutral."""
    p = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
    sad_idx = EMOTION_LABELS.index("sad")
    neutral_idx = EMOTION_LABELS.index("neutral")

    # Sad = 0.25 (top), Neutral = 0.20 -> diff = 0.05 < 0.12
    p[sad_idx] = 0.25
    p[neutral_idx] = 0.20
    for i in range(len(EMOTION_LABELS)):
        if i not in (sad_idx, neutral_idx):
            p[i] = 0.11
    p /= p.sum()

    assert apply_neutral_gate(p, threshold=0.12) == "neutral"


def test_apply_neutral_gate_sad_retained_when_confident():
    """Sad with margin >= 0.12 over Neutral should be retained."""
    p = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
    sad_idx = EMOTION_LABELS.index("sad")
    neutral_idx = EMOTION_LABELS.index("neutral")

    # Sad = 0.50, Neutral = 0.20 -> diff = 0.30 >= 0.12
    p[sad_idx] = 0.50
    p[neutral_idx] = 0.20
    for i in range(len(EMOTION_LABELS)):
        if i not in (sad_idx, neutral_idx):
            p[i] = 0.06
    p /= p.sum()

    assert apply_neutral_gate(p, threshold=0.12) == "sad"


def test_apply_neutral_gate_angry_fallback():
    """Angry with margin < 0.12 over Neutral should fall back to Neutral."""
    p = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
    angry_idx = EMOTION_LABELS.index("angry")
    neutral_idx = EMOTION_LABELS.index("neutral")

    # Angry = 0.24 (top), Neutral = 0.19 -> diff = 0.05 < 0.12
    p[angry_idx] = 0.24
    p[neutral_idx] = 0.19
    for i in range(len(EMOTION_LABELS)):
        if i not in (angry_idx, neutral_idx):
            p[i] = 0.114
    p /= p.sum()

    assert apply_neutral_gate(p, threshold=0.12) == "neutral"


def test_apply_neutral_gate_happy_not_gated():
    """Non-sad/angry emotions like Happy are never overridden by the neutral gate."""
    probs = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
    happy_idx = EMOTION_LABELS.index("happy")
    neutral_idx = EMOTION_LABELS.index("neutral")

    # Happy = 0.32, Neutral = 0.30 -> diff = 0.02 (< 0.12), but Happy is NOT gated
    probs[happy_idx] = 0.32
    probs[neutral_idx] = 0.30
    probs /= probs.sum()

    assert apply_neutral_gate(probs, threshold=0.12) == "happy"


def test_apply_neutral_gate_already_neutral():
    """Neutral top prediction returns neutral."""
    probs = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
    probs[EMOTION_LABELS.index("neutral")] = 1.0
    assert apply_neutral_gate(probs, threshold=0.12) == "neutral"


def test_apply_neutral_gate_disabled_threshold():
    """With threshold=0, neutral gate is effectively inactive."""
    probs = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
    probs[EMOTION_LABELS.index("sad")] = 0.35
    probs[EMOTION_LABELS.index("neutral")] = 0.34
    probs /= probs.sum()

    assert apply_neutral_gate(probs, threshold=0.0) == "sad"


class MockEmotionClassifier(EmotionClassifier):
    def __init__(self, sequence: list[np.ndarray]):
        self.sequence = list(sequence)

    def predict(self, face: np.ndarray) -> EmotionResult:
        if self.sequence:
            probs = self.sequence.pop(0)
        else:
            probs = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
            probs[EMOTION_LABELS.index("neutral")] = 1.0
        label = EMOTION_LABELS[int(np.argmax(probs))]
        return EmotionResult(label=label, probs=probs)


class FakeFaceDetector:
    def __init__(self, boxes: list[tuple[int, int, int, int]]):
        self.boxes = boxes

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        crop = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
        return [DetectedFace(box=box, face=crop, score=0.99) for box in self.boxes]


def test_pipeline_per_track_ema_and_neutral_gating():
    """Verify Pipeline applies EMA smoothing per track across frames and applies neutral gate."""
    # Mild sad: sad = 0.35, neutral = 0.28 -> diff = 0.07 (< 0.12)
    p_mild_sad = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
    p_mild_sad[EMOTION_LABELS.index("sad")] = 0.35
    p_mild_sad[EMOTION_LABELS.index("neutral")] = 0.28
    p_mild_sad /= p_mild_sad.sum()

    # Strong sad: sad = 0.70, neutral = 0.10 -> diff = 0.60
    p_strong_sad = np.zeros(len(EMOTION_LABELS), dtype=np.float32)
    p_strong_sad[EMOTION_LABELS.index("sad")] = 0.70
    p_strong_sad[EMOTION_LABELS.index("neutral")] = 0.10
    p_strong_sad /= p_strong_sad.sum()

    mock_emo = MockEmotionClassifier([p_mild_sad, p_strong_sad])
    detector = FakeFaceDetector([(50, 50, 100, 100)])

    pipeline = Pipeline(
        detector=detector,
        liveness=DummyLiveness(),
        embedder=DummyEmbedder(),
        emotion=mock_emo,
        gallery=InMemoryGallery("cosine", 0.45),
        emotion_every_n=1,
        emotion_ema_alpha=0.50,
        emotion_neutral_gate=0.12,
    )

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Frame 0: Track 0 initialized
    results0 = pipeline(0, frame)
    assert len(results0) == 1
    track_id = results0[0].track_id
    # Raw is mild sad, but neutral gate triggers -> label is neutral
    assert results0[0].emotion.label == "neutral"
    assert track_id in pipeline._emotion_cache
    np.testing.assert_allclose(pipeline._emotion_cache[track_id].probs, p_mild_sad)

    # Frame 1: EMA update with alpha=0.50
    results1 = pipeline(1, frame)
    expected_probs = 0.50 * p_mild_sad + 0.50 * p_strong_sad
    expected_probs /= expected_probs.sum()
    np.testing.assert_allclose(pipeline._emotion_cache[track_id].probs, expected_probs, atol=1e-5)
    # Strong enough for sad
    assert results1[0].emotion.label == "sad"


def test_pipeline_track_cleanup():
    """Verify that when a track is removed or marked spoof, emotion state is cleared."""
    detector = FakeFaceDetector([(50, 50, 100, 100)])
    pipeline = Pipeline(
        detector=detector,
        liveness=DummyLiveness(),
        embedder=DummyEmbedder(),
        emotion=DummyEmotion(),
        gallery=InMemoryGallery("cosine", 0.45),
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Detect face
    [res] = pipeline(0, frame)
    track_id = res.track_id
    assert track_id in pipeline._emotion_cache

    # Empty frame: tracker marks missed, eventually removed
    detector.boxes = []
    # io_tracker default max_missed is 5; advance frames to clear
    for i in range(1, 10):
        pipeline(i, frame)

    assert track_id not in pipeline._emotion_cache


def test_torch_emotion_classifier_center_crop():
    """Test TorchEmotionClassifier preprocess center-cropping logic."""
    pytest.importorskip("torch")
    from smartattend.common.config import resolve
    from smartattend.emotion.inference import TorchEmotionClassifier

    weights = resolve("weights/emotion/resnet18_best.pth")
    if not weights.is_file():
        pytest.skip("weights/emotion/resnet18_best.pth not found")

    cfg_emo = {
        "backbone": "resnet18",
        "input_size": 96,
        "center_crop_ratio": 0.56,
    }
    classifier = TorchEmotionClassifier(weights=weights, cfg_emo=cfg_emo, device="cpu")

    assert classifier.center_crop_ratio == 0.56

    # Verify preprocess works on 112x112 input
    face_112 = np.full((112, 112, 3), 128, dtype=np.uint8)
    preprocessed = classifier.preprocess(face_112)
    assert preprocessed.shape == (1, 96, 96)
    assert preprocessed.dtype == np.float32

    # Predict test
    result = classifier.predict(face_112)
    assert result.label in EMOTION_LABELS
    assert result.probs.shape == (len(EMOTION_LABELS),)
