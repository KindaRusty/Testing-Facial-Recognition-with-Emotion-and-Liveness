"""Pipeline tests with fake models: order, SPOOF early stop, matching and emotion skipping. No camera or mediapipe."""

import numpy as np
import pytest

from smartattend.app.gallery import InMemoryGallery
from smartattend.app.pipeline import UNCLEAR, UNKNOWN, Pipeline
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
        gallery or InMemoryGallery("cosine", 0.45),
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
    gallery = InMemoryGallery("cosine", 0.45)
    gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(face.face)])
    [result] = build([face], gallery=gallery)(0, frame)
    assert result.status == "known"
    assert (result.employee_id, result.name) == ("EMP001", "John Smith")
    assert result.match_score == pytest.approx(1.0, abs=1e-4)


def test_stranger_below_threshold_stays_unknown(frame):
    gallery = InMemoryGallery("cosine", 0.45)
    gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(make_face(seed=1).face)])
    [result] = build([make_face(seed=2)], gallery=gallery)(0, frame)
    assert result.status == "unknown"
    assert result.match_score < 0.45


def test_euclidean_threshold_is_a_distance():
    emb = DummyEmbedder().embed(make_face().face)
    gallery = InMemoryGallery("euclidean", 0.5)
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


# --- Two faces in the frame (#52) ---


def face_at(x, seed):
    face = make_face(seed)
    return DetectedFace(box=(x, 80, 120, 120), face=face.face, score=face.score)


class LivenessByCrop:
    """REAL for the crops in `real`, SPOOF for every other crop."""

    def __init__(self, real):
        self.real = [crop.tobytes() for crop in real]

    def check(self, face):
        is_real = face.tobytes() in self.real
        return LivenessResult(is_real=is_real, score=0.9 if is_real else 0.1)


def test_two_faces_get_their_own_track_identity_and_emotion(frame):
    left, right = face_at(40, seed=1), face_at(400, seed=2)
    gallery = InMemoryGallery("cosine", 0.45)
    gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(left.face)])
    emotion = CountingEmotion()
    pipeline = build([left, right], gallery=gallery, emotion=emotion, every_n=3)

    frames = [pipeline(i, frame) for i in range(4)]
    assert all(len(results) == 2 for results in frames)
    first, last = frames[0], frames[-1]
    assert first[0].track_id != first[1].track_id
    assert [r.track_id for r in last] == [r.track_id for r in first]  # tracks are stable across frames
    assert (first[0].status, first[0].employee_id) == ("known", "EMP001")
    assert first[1].status == "unknown"
    assert all(r.emotion is not None for results in frames for r in results)
    assert emotion.calls == 4  # frames 0 and 3, for each of the two faces


def test_spoof_next_to_a_real_face_only_stops_the_spoof(frame):
    real, spoof = face_at(40, seed=1), face_at(400, seed=2)
    embedder = CountingEmbedder()
    pipeline = build([real, spoof], liveness=LivenessByCrop([real.face]), embedder=embedder)
    first, second = pipeline(0, frame)
    assert first.status == "unknown" and first.emotion is not None
    assert second.status == "spoof" and second.name is None and second.emotion is None
    assert embedder.calls == 1  # only the real face was embedded


# --- Recognition tuning (group A): per-sample gallery, margin, quality gate, smoothed label ---


def unit(*values):
    v = np.asarray(values, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_gallery_keeps_every_sample_instead_of_the_mean():
    # Frontal and profile samples point in different directions; their mean matches neither well
    frontal, profile = unit(1, 0, 0), unit(0, 1, 0)
    gallery = InMemoryGallery("cosine", 0.9, top_k=1)
    gallery.enroll("EMP001", "John Smith", [frontal, profile])
    employee_id, _, score = gallery.identify(frontal)
    assert employee_id == "EMP001" and score == pytest.approx(1.0, abs=1e-5)
    # The old mean template would score cos(45 deg) = 0.71 < 0.9 and reject this face
    assert float(unit(1, 1, 0) @ frontal) < 0.9


def test_top_k_averages_the_best_samples():
    gallery = InMemoryGallery("cosine", 0.0, top_k=2)
    gallery.enroll("EMP001", "John Smith", [unit(1, 0, 0), unit(1, 1, 0), unit(0, 0, 1)])
    _, _, score = gallery.identify(unit(1, 0, 0))
    assert score == pytest.approx((1.0 + 2 ** -0.5) / 2, abs=1e-5)  # top-2 of {1, 0.71, 0}


def test_top_k_larger_than_samples_uses_all_of_them():
    gallery = InMemoryGallery("cosine", 0.0, top_k=5)
    gallery.enroll("EMP001", "John Smith", [unit(1, 0, 0)])
    assert gallery.identify(unit(1, 0, 0))[2] == pytest.approx(1.0, abs=1e-5)


def test_ambiguous_match_between_two_people_is_unknown():
    gallery = InMemoryGallery("cosine", 0.5, min_margin=0.1)
    gallery.enroll("EMP001", "A", [unit(1, 0.05, 0)])
    gallery.enroll("EMP002", "B", [unit(1, -0.05, 0)])
    employee_id, _, score = gallery.identify(unit(1, 0, 0))
    assert employee_id is None and score > 0.5  # above threshold, but A and B are almost tied


def test_clear_winner_passes_the_margin():
    gallery = InMemoryGallery("cosine", 0.5, min_margin=0.1)
    gallery.enroll("EMP001", "A", [unit(1, 0, 0)])
    gallery.enroll("EMP002", "B", [unit(0, 1, 0)])
    assert gallery.identify(unit(1, 0.1, 0))[0] == "EMP001"


def test_margin_is_ignored_with_a_single_person():
    gallery = InMemoryGallery("cosine", 0.5, min_margin=0.5)
    gallery.enroll("EMP001", "A", [unit(1, 0, 0)])
    assert gallery.identify(unit(1, 0, 0))[0] == "EMP001"


def test_score_of_returns_one_persons_score():
    gallery = InMemoryGallery("cosine", 0.5)
    gallery.enroll("EMP001", "A", [unit(1, 0, 0)])
    assert gallery.score_of("EMP001", unit(1, 0, 0)) == pytest.approx(1.0, abs=1e-5)
    assert gallery.score_of("NOPE", unit(1, 0, 0)) is None


def test_low_detector_score_is_unclear_not_guessed(frame):
    face = make_face(seed=1)
    gallery = InMemoryGallery("cosine", 0.45)
    gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(face.face)])
    pipeline = build([DetectedFace(face.box, face.face, score=0.5)], gallery=gallery)
    pipeline.min_det_score = 0.7
    [result] = pipeline(0, frame)
    assert result.unclear and result.status == "unknown"
    assert result.name == UNCLEAR and result.employee_id is None
    assert result.embedding is not None  # still computed, registration reuses it


def test_blurry_crop_is_unclear(frame):
    flat = np.full((FACE_SIZE, FACE_SIZE, 3), 128, dtype=np.uint8)  # Laplacian variance 0
    pipeline = build([DetectedFace((100, 80, 120, 120), flat, score=0.95)])
    pipeline.min_sharpness = 40
    [result] = pipeline(0, frame)
    assert result.unclear and result.name == UNCLEAR


def test_quality_gate_is_off_by_default(frame):
    [result] = build([DetectedFace((100, 80, 120, 120), make_face().face, score=0.1)])(0, frame)
    assert not result.unclear and result.name == UNKNOWN


def test_rank_and_decide():
    gallery = InMemoryGallery("cosine", 0.5, min_margin=0.1)
    gallery.enroll("EMP001", "A", [unit(1, 0, 0)])
    gallery.enroll("EMP002", "B", [unit(0, 1, 0)])
    ranked = gallery.rank(unit(1, 0.2, 0))
    assert [pid for _, pid, _ in ranked] == ["EMP001", "EMP002"] and ranked[0][0] > ranked[1][0]
    assert gallery.decide(ranked)[0] == "EMP001" and gallery.decide([]) == (None, None, None)


def test_unknown_face_still_reports_its_closest_person(frame):
    gallery = InMemoryGallery("cosine", 0.45)
    gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(make_face(seed=1).face)])
    [result] = build([make_face(seed=2)], gallery=gallery)(0, frame)
    assert result.status == "unknown"
    assert result.closest[0] == "John Smith" and result.closest[1] == pytest.approx(result.match_score)


def test_debug_csv_logs_one_row_per_face(frame, tmp_path):
    path = tmp_path / "scores" / "webcam.csv"
    pipeline = build([make_face(seed=1)])
    pipeline.gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(make_face(seed=1).face)])
    pipeline = Pipeline(pipeline.detector, pipeline.liveness, pipeline.embedder, pipeline.emotion,
                        pipeline.gallery, debug_csv=path)
    for i in range(3):
        pipeline(i, frame)
    pipeline.close()
    rows = path.read_text(encoding="utf-8").splitlines()
    assert rows[0] == "time,track_id,best_id,best_score,second_score,det_score,sharpness,shown_id"
    assert len(rows) == 4 and rows[1].split(",")[2] == "EMP001" and rows[1].endswith(",EMP001")


class ScriptedLiveness:
    """Returns the given P(real) scores in order, one per check() call."""

    threshold = 0.5

    def __init__(self, scores):
        self.scores = list(scores)

    def check(self, face):
        s = self.scores.pop(0)
        return LivenessResult(is_real=s >= self.threshold, score=s)


def test_liveness_score_is_smoothed_per_track(frame):
    # one bad frame (0.2) among good ones stays REAL with a 3-frame window ...
    pipeline = Pipeline(FakeDetector([make_face()]), ScriptedLiveness([0.9, 0.9, 0.2, 0.9]), CountingEmbedder(),
                        CountingEmotion(), InMemoryGallery("cosine", 0.45), liveness_smooth_window=3)
    shown = [pipeline(i, frame)[0].liveness for i in range(4)]
    assert all(live.is_real for live in shown)
    assert shown[2].score == pytest.approx((0.9 + 0.9 + 0.2) / 3)
    # ... while a run of spoof frames turns it SPOOF
    pipeline = Pipeline(FakeDetector([make_face()]), ScriptedLiveness([0.9, 0.1, 0.1, 0.1]), CountingEmbedder(),
                        CountingEmotion(), InMemoryGallery("cosine", 0.45), liveness_smooth_window=3)
    assert [pipeline(i, frame)[0].status for i in range(4)][-1] == "spoof"


def test_liveness_window_1_keeps_the_raw_result(frame):
    pipeline = build([make_face()], liveness=ScriptedLiveness([0.3]))
    [result] = pipeline(0, frame)
    assert result.status == "spoof" and result.liveness.score == pytest.approx(0.3)
