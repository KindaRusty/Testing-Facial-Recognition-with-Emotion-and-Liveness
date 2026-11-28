"""Unknown-visitor and spoof-attempt alerts (Kien's innovation, #53). The evaluation table of
TV4 plan section 5 as unit tests: one visitor for 60 s -> 1 key, two visitors -> 2 keys,
phone attack -> 1 alert. No Qt, no camera."""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from smartattend.app.alerts import SecurityMonitor, SecuritySettings, snapshot_crop
from smartattend.app.attendance_db import AttendanceDB
from smartattend.app.gallery import InMemoryGallery
from smartattend.app.pipeline import UNKNOWN, FaceResult, Pipeline
from smartattend.common.config import load_config
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness
from smartattend.common.interfaces import EMBEDDING_DIM, FACE_SIZE, DetectedFace, LivenessResult

T0 = datetime(2026, 11, 19, 8, 30, 0)
FPS = 10
FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def unit(seed, dim=128):  # random 128-d unit vectors: cosine between two seeds is ~0 +- 0.09
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def noisy(base, seed, scale=0.05):
    v = base + np.random.default_rng(seed).normal(scale=scale, size=base.shape).astype(np.float32)
    return v / np.linalg.norm(v)


def stranger(track_id, emb, box=(100, 80, 120, 120)):
    face = np.full((FACE_SIZE, FACE_SIZE, 3), 128, dtype=np.uint8)
    return FaceResult(box, 0.95, LivenessResult(True, 0.9), name=UNKNOWN, embedding=emb, face=face,
                      track_id=track_id)


def spoof(track_id, box=(100, 80, 120, 120)):
    return FaceResult(box, 0.95, LivenessResult(False, 0.1), track_id=track_id)


def employee(track_id, emb):
    return FaceResult((100, 80, 120, 120), 0.95, LivenessResult(True, 0.9), name="John", employee_id="EMP001",
                      match_score=0.9, embedding=emb, track_id=track_id)


def monitor(db=None, snapshot_dir=None, **kwargs):
    return SecurityMonitor(SecuritySettings(threshold=0.45, snapshot_dir=snapshot_dir, **kwargs), db)


def run(mon, make_results, seconds, start=T0):
    """Feed `seconds` of frames; make_results(i) -> list of FaceResult. Returns every alert raised."""
    alerts = []
    for i in range(int(seconds * FPS)):
        alerts += mon.update(make_results(i), FRAME, start + timedelta(seconds=i / FPS))
    return alerts


def test_one_visitor_for_60_seconds_is_one_key_and_one_alert(tmp_path):
    db = AttendanceDB()
    mon = monitor(db, snapshot_dir=tmp_path)
    face = unit(1)
    alerts = run(mon, lambda i: [stranger(1, noisy(face, i))], 60)
    assert len(alerts) == 1 and alerts[0].event_type == "unknown" and alerts[0].new_visitor
    assert alerts[0].timestamp == T0 + timedelta(seconds=3)  # unknown_alert_seconds
    assert mon.n_visitors == 1
    [(key, event, snapshot)] = db._query("SELECT visitor_key, event_type, snapshot_path FROM unknown_events")
    assert (key, event) == (1, "unknown") and snapshot.endswith(".jpg")
    assert Path(snapshot).parent == tmp_path and Path(snapshot).exists()
    assert alerts[0].snapshot_path == Path(snapshot)


def test_visitor_who_leaves_and_comes_back_keeps_the_key_without_a_second_alert():
    mon = monitor()
    face = unit(1)
    first = run(mon, lambda i: [stranger(1, noisy(face, i))], 10)
    mon.forget([1])  # left the frame
    back = run(mon, lambda i: [stranger(2, noisy(face, 100 + i))], 10, start=T0 + timedelta(seconds=30))
    assert len(first) == 1 and back == []  # inside visitor_alert_cooldown_seconds
    assert mon.n_visitors == 1


def test_returning_visitor_alerts_again_after_the_cooldown():
    mon = monitor(visitor_alert_cooldown_seconds=60)
    face = unit(1)
    run(mon, lambda i: [stranger(1, noisy(face, i))], 5)
    mon.forget([1])
    later = run(mon, lambda i: [stranger(2, noisy(face, i))], 5, start=T0 + timedelta(minutes=5))
    assert len(later) == 1 and later[0].visitor_key == 1 and not later[0].new_visitor


def test_two_different_visitors_get_two_keys():
    mon = monitor()
    a, b = unit(1), unit(2)
    alerts = run(mon, lambda i: [stranger(1, noisy(a, i))], 5)
    mon.forget([1])
    alerts += run(mon, lambda i: [stranger(2, noisy(b, i))], 5, start=T0 + timedelta(seconds=10))
    assert [x.visitor_key for x in alerts] == [1, 2]
    assert mon.n_visitors == 2


def test_two_visitors_at_the_same_time_get_two_keys():
    mon = monitor()
    a, b = unit(1), unit(2)
    alerts = run(mon, lambda i: [stranger(1, noisy(a, i)), stranger(2, noisy(b, i), box=(400, 80, 120, 120))], 5)
    assert sorted(x.visitor_key for x in alerts) == [1, 2]


def test_short_unknown_glimpse_is_not_a_visitor():
    """An employee is 'Unknown' for the first frames until the 5-of-8 vote: that must not alert."""
    mon = monitor()
    face = unit(1)
    alerts = run(mon, lambda i: [stranger(1, face) if i < 5 else employee(1, face)], 10)
    assert alerts == [] and mon.n_visitors == 0


def test_known_frames_reset_the_stranger_streak():
    mon = monitor()
    face = unit(1)
    # 2 s unknown, 1 s recognised, 2 s unknown: never 3 s in a row
    alerts = run(mon, lambda i: [employee(1, face) if 20 <= i < 30 else stranger(1, face)], 5)
    assert alerts == []


def test_unclear_frames_do_not_break_the_streak():
    mon = monitor()
    face = unit(1)

    def results(i):
        r = stranger(1, face)
        r.unclear = i % 3 == 0  # every third crop fails the quality gate
        return [r]

    assert len(run(mon, results, 5)) == 1


def test_visitor_key_is_shown_on_every_later_frame():
    mon = monitor()
    face = unit(1)
    shown = []
    for i in range(50):
        r = stranger(1, face)
        mon.update([r], FRAME, T0 + timedelta(seconds=i / FPS))
        shown.append(r.visitor_key)
    assert shown[:30] == [None] * 30 and set(shown[30:]) == {1}


def test_phone_attack_is_one_spoof_alert(tmp_path):
    db = AttendanceDB()
    mon = monitor(db, snapshot_dir=tmp_path)
    alerts = run(mon, lambda i: [spoof(1)], 20)
    assert len(alerts) == 1 and alerts[0].event_type == "spoof_attempt"
    assert alerts[0].timestamp == T0 + timedelta(seconds=1.5)
    assert db._query("SELECT event_type FROM unknown_events") == [("spoof_attempt",)]


def test_flickering_or_redetected_phone_stays_one_alert():
    mon = monitor()
    alerts = run(mon, lambda i: [spoof(1)], 3)
    mon.forget([1])  # the phone is re-detected under a new track
    alerts += run(mon, lambda i: [spoof(2)], 3, start=T0 + timedelta(seconds=5))
    assert len(alerts) == 1  # spoof_alert_cooldown_seconds


def test_brief_spoof_frames_do_not_alert():
    mon = monitor()
    face = unit(1)
    assert run(mon, lambda i: [spoof(1) if i % 10 < 3 else employee(1, face)], 10) == []


def test_visitor_keys_continue_after_a_restart(tmp_path):
    path = tmp_path / "smartattend.db"
    db = AttendanceDB(path)
    db.log_unknown(7, "unknown", timestamp=T0)
    db.close()
    mon = monitor(AttendanceDB(path))
    alerts = run(mon, lambda i: [stranger(1, unit(1))], 5)
    assert alerts[0].visitor_key == 8


def test_euclidean_threshold_is_a_distance():
    mon = SecurityMonitor(SecuritySettings(metric="euclidean", threshold=1.0))
    a = unit(1)
    run(mon, lambda i: [stranger(1, noisy(a, i))], 5)
    mon.forget([1])
    run(mon, lambda i: [stranger(2, noisy(a, 50 + i))], 5, start=T0 + timedelta(seconds=20))
    assert mon.n_visitors == 1


def test_snapshot_crop_adds_context_and_clips_to_the_frame():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    assert snapshot_crop(frame, (50, 20, 40, 40)).shape == (80, 80, 3)
    assert snapshot_crop(frame, (180, 80, 40, 40)).shape == (40, 40, 3)  # clipped at the right and bottom
    assert snapshot_crop(None, (0, 0, 10, 10)) is None


def test_settings_from_config_use_the_visitor_threshold():
    cfg = load_config()
    settings = SecuritySettings.from_config(cfg)
    assert settings.metric == cfg["recognition"]["metric"]
    assert settings.threshold == cfg["app"]["visitor_threshold"]
    assert settings.threshold > cfg["recognition"]["threshold"]  # averaged embeddings need a stricter cut
    assert settings.unknown_alert_seconds == cfg["app"]["unknown_alert_seconds"]
    assert settings.snapshot_dir is not None and settings.snapshot_dir.name == "unknown"


# ---- Through the pipeline ----------------------------------------------------------------------

class StillDetector:
    def __init__(self, crop):
        self.crop = crop

    def detect(self, frame_bgr):
        return [DetectedFace(box=(100, 80, 120, 120), face=self.crop, score=0.95)]


class AlwaysSpoof:
    def check(self, face):
        return LivenessResult(False, 0.05)


def test_pipeline_raises_the_alert_and_logs_it():
    crop = np.random.default_rng(3).integers(0, 256, (FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
    db = AttendanceDB()
    clock = iter(T0 + timedelta(seconds=i / FPS) for i in range(100))
    pipeline = Pipeline(StillDetector(crop), DummyLiveness(), DummyEmbedder(), DummyEmotion(),
                        InMemoryGallery("cosine", 0.45), attendance_db=db, clock=lambda: next(clock),
                        security=monitor(db))
    results = [pipeline(i, FRAME)[0] for i in range(40)]
    alerted = [i for i, r in enumerate(results) if r.alert is not None]
    assert alerted == [30]
    assert results[30].visitor_key == 1 and results[39].visitor_key == 1
    assert pipeline.last_alerts == []  # only the frame that raised it carries it
    assert db._query("SELECT visitor_key, event_type FROM unknown_events") == [(1, "unknown")]


def test_pipeline_spoof_alert():
    crop = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
    db = AttendanceDB()
    clock = iter(T0 + timedelta(seconds=i / FPS) for i in range(100))
    pipeline = Pipeline(StillDetector(crop), AlwaysSpoof(), DummyEmbedder(), DummyEmotion(),
                        InMemoryGallery("cosine", 0.45), attendance_db=db, clock=lambda: next(clock),
                        security=monitor(db))
    for i in range(30):
        pipeline(i, FRAME)
    assert db._query("SELECT event_type FROM unknown_events") == [("spoof_attempt",)]


def test_pipeline_without_security_monitor_never_alerts():
    crop = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
    clock = iter(T0 + timedelta(seconds=i / FPS) for i in range(100))
    pipeline = Pipeline(StillDetector(crop), DummyLiveness(), DummyEmbedder(), DummyEmotion(),
                        InMemoryGallery("cosine", 0.45), clock=lambda: next(clock))
    assert all(pipeline(i, FRAME)[0].alert is None for i in range(40))


def test_visitor_threshold_falls_back_to_the_recognition_threshold():
    cfg = load_config()
    del cfg["app"]["visitor_threshold"]
    assert SecuritySettings.from_config(cfg).threshold == cfg["recognition"]["threshold"]


def test_similar_but_different_visitors_stay_apart_at_the_visitor_threshold():
    """Two strangers whose mean embeddings have cosine 0.6 (like two team members on one webcam)."""
    a = np.zeros(EMBEDDING_DIM, dtype=np.float32); a[0] = 1.0
    b = np.zeros(EMBEDDING_DIM, dtype=np.float32); b[0], b[1] = 0.6, 0.8
    assert abs(float(a @ b) - 0.6) < 1e-6

    def same_visitor(threshold):
        mon = SecurityMonitor(SecuritySettings(threshold=threshold))
        first, _ = mon._match_or_add(a, 10)
        second, _ = mon._match_or_add(b, 10)
        return first.key == second.key

    assert same_visitor(0.335)       # recognition threshold: merged into one visitor
    assert not same_visitor(0.70)    # visitor threshold: two visitors
