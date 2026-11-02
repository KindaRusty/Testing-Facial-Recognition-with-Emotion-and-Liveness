"""Pipeline tests with fake models: order, SPOOF early stop, matching and emotion skipping. No camera or mediapipe."""

import numpy as np
import pytest

from smartattend.app.face_gallery import FaceGallery
from smartattend.app.pipeline import UNKNOWN, Pipeline
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness
from smartattend.common.interfaces import FACE_SIZE, DetectedFace, LivenessResult


class FakeDetector:
    """Returns the same faces for every frame."""

    def __init__(self, faces):
        self.faces = faces

    def detect(self, frame_bgr):
        return list(self.faces)


class FixedLiveness:
    def __init__(self, is_real):
        self.is_real = is_real

    def check(self, face):
        return LivenessResult(is_real=self.is_real, score=0.9 if self.is_real else 0.1)


class CountingEmbedder(DummyEmbedder):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def embed(self, face):
        self.calls += 1
        return super().embed(face)


class CountingEmotion(DummyEmotion):
    def __init__(self):
        self.calls = 0

    def predict(self, face):
        self.calls += 1
        return super().predict(face)


def make_face(seed=0):
    rng = np.random.default_rng(seed)
    crop = rng.integers(0, 256, (FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
    return DetectedFace(box=(100, 80, 120, 120), face=crop, score=0.95)


@pytest.fixture
def frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def build(faces, liveness=None, embedder=None, emotion=None, gallery=None, every_n=3):
    return Pipeline(
        FakeDetector(faces),
        liveness or DummyLiveness(),
        embedder or CountingEmbedder(),
        emotion or CountingEmotion(),
        gallery or FaceGallery(metric="cosine", threshold=0.45),
        emotion_every_n=every_n,
    )


def test_no_face_gives_no_results(frame):
    assert build([])(0, frame) == []


def test_real_face_with_empty_gallery_is_unknown_neutral(frame):
    [result] = build([make_face()])(0, frame)
    assert result.status == "unknown"
    assert result.name == UNKNOWN and result.employee_id is None
    assert result.liveness.is_real
    assert result.emotion.label == "neutral"


def test_spoof_stops_after_liveness(frame):
    embedder, emotion = CountingEmbedder(), CountingEmotion()
    pipeline = build([make_face()], liveness=FixedLiveness(False), embedder=embedder, emotion=emotion)
    [result] = pipeline(0, frame)
    assert result.status == "spoof"
    assert result.name is None and result.emotion is None
    assert embedder.calls == 0 and emotion.calls == 0


def test_enrolled_face_is_recognised(frame):
    face = make_face(seed=1)
    gallery = FaceGallery(metric="cosine", threshold=0.45)
    gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(face.face)])
    [result] = build([face], gallery=gallery)(0, frame)
    assert result.status == "known"
    assert (result.employee_id, result.name) == ("EMP001", "John Smith")
    assert result.match_score == pytest.approx(1.0, abs=1e-4)


def test_stranger_below_threshold_stays_unknown(frame):
    gallery = FaceGallery(metric="cosine", threshold=0.45)
    gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(make_face(seed=1).face)])
    [result] = build([make_face(seed=2)], gallery=gallery)(0, frame)
    assert result.status == "unknown"
    assert result.match_score < 0.45


def test_euclidean_threshold_is_a_distance():
    emb = DummyEmbedder().embed(make_face().face)
    gallery = FaceGallery(metric="euclidean", threshold=0.5)
    gallery.enroll("EMP001", "John Smith", [emb])
    assert gallery.identify(emb)[0] == "EMP001"  # distance 0 <= 0.5
    assert gallery.identify(-emb)[0] is None  # distance 2 > 0.5


def test_emotion_runs_every_n_frames_and_reuses_the_last_result(frame):
    emotion = CountingEmotion()
    pipeline = build([make_face()], emotion=emotion, every_n=3)
    results = [pipeline(i, frame) for i in range(6)]
    assert emotion.calls == 2  # frames 0 and 3
    assert all(r[0].emotion.label == "neutral" for r in results)


def test_new_face_gets_emotion_even_on_a_skipped_frame(frame):
    emotion = CountingEmotion()
    pipeline = build([make_face()], emotion=emotion, every_n=3)
    pipeline.detector.faces = []
    pipeline(0, frame)
    pipeline.detector.faces = [make_face()]
    [result] = pipeline(1, frame)  # frame 1 is skipped, but this face has no cached emotion yet
    assert result.emotion is not None and emotion.calls == 1


def test_timings_cover_every_stage(frame):
    pipeline = build([make_face()])
    pipeline(0, frame)
    assert set(pipeline.timings) == {"detection", "liveness", "recognition", "emotion"}
    assert all(ms >= 0 for ms in pipeline.timings.values())
