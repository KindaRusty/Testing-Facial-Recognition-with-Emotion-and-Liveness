"""Attendance logic, attendance tables and their use in the pipeline (issue #48). No Qt, no camera."""

import sqlite3
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from smartattend.app.attendance import AttendanceDecider
from smartattend.app.attendance_db import AttendanceDB
from smartattend.app.gallery import InMemoryGallery
from smartattend.app.pipeline import Pipeline
from smartattend.common.config import load_config
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness
from smartattend.common.interfaces import FACE_SIZE, DetectedFace, LivenessResult

T0 = datetime(2026, 11, 2, 8, 30, 0)


def frames(n, start=T0, fps=10):
    return [start + timedelta(seconds=i / fps) for i in range(n)]


def decider(**kwargs):
    return AttendanceDecider(live_frames_required=8, vote_window=8, votes_required=5, cooldown_minutes=30, **kwargs)


# ---- Decision logic ------------------------------------------------------------------------

def test_eight_consecutive_real_frames_log_exactly_once():
    d = decider()
    logged = [d.update(1, True, "EMP001", t) for t in frames(20)]
    assert logged[:7] == [None] * 7
    assert logged[7] == "EMP001"
    assert logged[8:] == [None] * 12


def test_one_spoof_frame_resets_the_real_counter():
    d = decider()
    assert [d.update(1, True, "EMP001", t) for t in frames(7)] == [None] * 7  # one frame short
    assert d.update(1, False, None, T0 + timedelta(seconds=1)) is None
    after = [d.update(1, True, "EMP001", t) for t in frames(8, start=T0 + timedelta(seconds=2))]
    assert after[:7] == [None] * 7 and after[7] == "EMP001"


def test_majority_vote_needs_five_of_the_last_eight():
    d = decider()
    # 4 x unknown and 4 x EMP001: REAL streak is fine but the vote is 4/8
    ids = [None, "EMP001"] * 4
    assert all(d.update(1, True, e, t) is None for e, t in zip(ids, frames(8)))
    # one more EMP001 vote pushes out the oldest (unknown) one: 5 x EMP001 out of 8
    assert d.update(1, True, "EMP001", T0 + timedelta(seconds=1)) == "EMP001"


def test_split_identity_is_not_logged():
    d = decider()
    ids = ["EMP001", "EMP002"] * 6
    assert all(d.update(1, True, e, t) is None for e, t in zip(ids, frames(12)))


def test_cooldown_then_log_again():
    d = decider()
    for t in frames(8):
        d.update(1, True, "EMP001", t)
    assert d.checked_in_at("EMP001", T0 + timedelta(minutes=29)) is not None
    later = T0 + timedelta(minutes=31)
    d.forget(1)
    logged = [d.update(2, True, "EMP001", t) for t in frames(8, start=later)]
    assert logged[-1] == "EMP001"


def test_cooldown_survives_a_restart_through_the_database():
    db = AttendanceDB()
    db.log_attendance("EMP001", timestamp=T0 - timedelta(minutes=10))
    d = decider(last_checkin=db.last_checkin)  # fresh decider = app restarted
    assert all(d.update(1, True, "EMP001", t) is None for t in frames(20))
    assert d.checked_in_at("EMP001", T0) == T0 - timedelta(minutes=10)


def test_tracks_are_independent():
    d = decider()
    for t in frames(7):
        d.update(1, True, "EMP001", t)
        d.update(2, True, "EMP002", t)
    t = T0 + timedelta(seconds=1)
    assert d.update(2, False, None, t) is None  # spoof on track 2 only
    assert d.update(1, True, "EMP001", t) == "EMP001"


def test_from_config():
    d = AttendanceDecider.from_config(load_config())
    assert (d.live_frames_required, d.vote_window, d.votes_required, d.cooldown_minutes) == (8, 8, 5, 30)


# ---- Database ------------------------------------------------------------------------------

def test_attendance_rows_and_today_list():
    db = AttendanceDB()
    db.log_attendance("EMP001", 0.87, 0.96, "happy", timestamp=T0)
    db.log_attendance("EMP002", timestamp=T0 + timedelta(minutes=5))
    db.log_attendance("EMP001", timestamp=T0 - timedelta(days=1))
    assert db.last_checkin("EMP001") == T0
    assert db.last_checkin("EMP999") is None
    assert db.today_list(T0.date()) == [(T0 + timedelta(minutes=5), "EMP002"), (T0, "EMP001")]
    assert db.today_list(date(2026, 1, 1)) == []


def test_all_three_tables_of_issue_48_exist():
    db = AttendanceDB()
    tables = {name for (name,) in db._query("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"attendance", "emotion_log", "unknown_events"} <= tables


def test_emotion_log_rows():
    db = AttendanceDB()
    row = db.log_emotion("EMP001", "happy", 0.78, timestamp=T0)
    db.log_emotion("EMP002", "sad", timestamp=T0 + timedelta(seconds=10))
    assert db._query("SELECT id, employee_id, timestamp, emotion, confidence FROM emotion_log ORDER BY id") == [
        (row, "EMP001", "2026-11-02 08:30:00", "happy", 0.78),
        (row + 1, "EMP002", "2026-11-02 08:30:10", "sad", None),
    ]


def test_unknown_events_rows_and_event_type_check(tmp_path):
    db = AttendanceDB()
    db.log_unknown(1, "unknown", tmp_path / "visitor_1.jpg", timestamp=T0)
    db.log_unknown(2, "spoof_attempt", timestamp=T0)
    assert db._query("SELECT visitor_key, event_type, snapshot_path FROM unknown_events ORDER BY id") == [
        (1, "unknown", str(tmp_path / "visitor_1.jpg")),
        (2, "spoof_attempt", None),
    ]
    with pytest.raises(ValueError, match="event_type"):
        db.log_unknown(3, "intruder")
    with pytest.raises(sqlite3.IntegrityError):  # the table itself refuses other types too
        db._insert("INSERT INTO unknown_events (visitor_key, timestamp, event_type) VALUES (3, 'x', 'intruder')", ())


def test_database_file_is_created_with_its_folder(tmp_path):
    path = tmp_path / "app_data" / "smartattend.db"
    db = AttendanceDB(path)
    db.log_attendance("EMP001", timestamp=T0)
    db.close()
    assert AttendanceDB(path).last_checkin("EMP001") == T0  # persisted


# ---- Pipeline integration ------------------------------------------------------------------

class MovingDetector:
    """One face drifting slowly to the right, plus an optional SPOOF frame."""

    def __init__(self, crop):
        self.crop = crop
        self.i = 0

    def detect(self, frame_bgr):
        self.i += 1
        return [DetectedFace(box=(100 + 2 * self.i, 80, 120, 120), face=self.crop, score=0.95)]


class ScriptedLiveness:
    def __init__(self, spoof_frames=()):
        self.spoof_frames = set(spoof_frames)
        self.i = 0

    def check(self, face):
        real = self.i not in self.spoof_frames
        self.i += 1
        return LivenessResult(is_real=real, score=0.95 if real else 0.05)


def build_pipeline_with_attendance(liveness=None, emotion_log_seconds=0.0, enrolled=True):
    crop = np.random.default_rng(1).integers(0, 256, (FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
    gallery = InMemoryGallery("cosine", 0.45)
    if enrolled:
        gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(crop)])
    clock = iter(frames(100))
    db = AttendanceDB()
    pipeline = Pipeline(
        MovingDetector(crop), liveness or DummyLiveness(), DummyEmbedder(), DummyEmotion(), gallery,
        attendance=decider(last_checkin=db.last_checkin), attendance_db=db, clock=lambda: next(clock),
        emotion_log_seconds=emotion_log_seconds,
    )
    return pipeline, db


def test_pipeline_logs_one_checkin_with_a_stable_track():
    pipeline, db = build_pipeline_with_attendance()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = [pipeline(i, frame)[0] for i in range(20)]
    assert len({r.track_id for r in results}) == 1
    assert [r.new_checkin for r in results].count(True) == 1 and results[7].new_checkin
    assert results[6].checked_in_at is None and results[7].checked_in_at == T0 + timedelta(seconds=0.7)
    assert all(r.checked_in_at is not None for r in results[7:])
    [(ts, employee_id)] = db.today_list(T0.date())
    assert employee_id == "EMP001"


def test_pipeline_spoof_frame_delays_the_checkin():
    pipeline, db = build_pipeline_with_attendance(ScriptedLiveness(spoof_frames={5}))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = [pipeline(i, frame)[0] for i in range(20)]
    assert results[5].status == "spoof" and results[5].track_id == results[0].track_id
    assert [i for i, r in enumerate(results) if r.new_checkin] == [5 + 8]
    assert len(db.today_list(T0.date())) == 1


# ---- emotion_log written by the pipeline (TV3 plan section 4: at most 1 row / N seconds / person) ----

def _emotion_rows(db):
    return db._query("SELECT employee_id, timestamp, emotion, confidence FROM emotion_log ORDER BY id")


def test_pipeline_logs_the_emotion_of_an_identified_employee_once_per_interval():
    pipeline, db = build_pipeline_with_attendance(emotion_log_seconds=1.0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = [pipeline(i, frame)[0] for i in range(20)]  # 2 s at 10 FPS
    first_known = next(i for i, r in enumerate(results) if r.status == "known")
    assert first_known == 4  # the 5-of-8 vote: no row while the label is still "Unknown"
    # rows at 0.4 s and 1.4 s, not one per frame
    assert _emotion_rows(db) == [("EMP001", "2026-11-02 08:30:00", "neutral", 1.0),
                                 ("EMP001", "2026-11-02 08:30:01", "neutral", 1.0)]


def test_pipeline_does_not_log_emotions_of_strangers_spoofs_or_when_off():
    stranger, db = build_pipeline_with_attendance(emotion_log_seconds=1.0, enrolled=False)
    spoof, spoof_db = build_pipeline_with_attendance(ScriptedLiveness(spoof_frames=range(20)), 1.0)
    off, off_db = build_pipeline_with_attendance(emotion_log_seconds=0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(20):
        stranger(i, frame), spoof(i, frame), off(i, frame)
    assert _emotion_rows(db) == _emotion_rows(spoof_db) == _emotion_rows(off_db) == []
    assert len(off_db.today_list(T0.date())) == 1  # turning emotion_log off does not touch check-ins


# ---- Smoothed on-screen label (group A4) ---------------------------------------------------

def test_voted_identity_needs_the_vote_quorum():
    d = decider()
    for t in frames(4):
        d.update(1, True, "EMP001", t)
    assert d.voted_identity(1) is None  # 4 of 5 votes
    d.update(1, True, "EMP001", T0 + timedelta(seconds=1))
    assert d.voted_identity(1) == "EMP001"
    assert d.voted_identity(99) is None  # unknown track


class SwitchingEmbedder(DummyEmbedder):
    """Embeds frame i as `script[i]` - lets a test inject a one-frame misidentification."""

    def __init__(self, script):
        super().__init__()
        self.script = iter(script)

    def embed(self, face):
        return next(self.script)


def test_label_follows_the_vote_not_a_single_frame():
    a, b = np.eye(4, dtype=np.float32)[0], np.eye(4, dtype=np.float32)[1]
    gallery = InMemoryGallery("cosine", 0.5)
    gallery.enroll("EMP001", "Alice", [a])
    gallery.enroll("EMP002", "Bob", [b])
    script = [a] * 6 + [b] + [a] * 3  # frame 6 alone looks like Bob
    clock = iter(frames(20))
    crop = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
    pipeline = Pipeline(
        MovingDetector(crop), DummyLiveness(), SwitchingEmbedder(script), DummyEmotion(), gallery,
        attendance=decider(), clock=lambda: next(clock),
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = [pipeline(i, frame)[0] for i in range(len(script))]
    assert [r.name for r in results[:4]] == ["Unknown"] * 4  # no quorum yet
    assert results[4].name == "Alice"
    assert results[6].name == "Alice" and results[6].employee_id == "EMP001"  # Bob's frame is outvoted
    assert results[6].match_score == pytest.approx(0.0, abs=1e-5)  # score shown is Alice's on that frame


def test_stranger_one_lucky_frame_stays_unknown():
    a, stranger = np.eye(4, dtype=np.float32)[0], np.eye(4, dtype=np.float32)[2]
    gallery = InMemoryGallery("cosine", 0.5)
    gallery.enroll("EMP001", "Alice", [a])
    script = [stranger] * 3 + [a] + [stranger] * 4
    clock = iter(frames(20))
    crop = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
    pipeline = Pipeline(
        MovingDetector(crop), DummyLiveness(), SwitchingEmbedder(script), DummyEmotion(), gallery,
        attendance=decider(), clock=lambda: next(clock),
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = [pipeline(i, frame)[0] for i in range(len(script))]
    assert all(r.status == "unknown" for r in results)


# ---- A newcomer inheriting a track (webcam bug: stranger shown as the person just registered) ----

def test_no_checkin_on_a_frame_that_does_not_match_the_vote_winner():
    d = decider()
    ids = ["EMP001"] * 7 + [None]  # 7/8 votes for EMP001, but the 8th face matches nobody
    assert [d.update(1, True, e, t) for e, t in zip(ids, frames(8))] == [None] * 8
    assert d.update(1, True, "EMP001", T0 + timedelta(seconds=1)) == "EMP001"


def test_note_mismatch_resets_the_track_after_switch_frames():
    d = decider()
    for t in frames(8):
        d.update(1, True, "EMP001", t)
    assert d.note_mismatch(1, True) is False and d.voted_identity(1) == "EMP001"  # one bad frame is tolerated
    assert d.note_mismatch(1, False) is False  # matched again: the count starts over
    assert d.note_mismatch(1, True) is False
    assert d.note_mismatch(1, True) is True and d.voted_identity(1) is None  # 2 in a row: new person


def _pipeline_with_script(script, gallery, db=None):
    clock = iter(frames(len(script) + 5))
    crop = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
    return Pipeline(
        MovingDetector(crop), DummyLiveness(), SwitchingEmbedder(script), DummyEmotion(), gallery,
        attendance=decider(last_checkin=db.last_checkin if db else None), attendance_db=db,
        clock=lambda: next(clock),
    )


def test_stranger_who_inherits_the_track_is_unknown_and_never_checked_in():
    a, stranger = np.eye(4, dtype=np.float32)[0], np.eye(4, dtype=np.float32)[2]
    gallery = InMemoryGallery("cosine", 0.5)
    gallery.enroll("EMP001", "Alice", [a])
    db = AttendanceDB()
    # Alice stands 6 frames (no check-in yet: needs 8), then a stranger takes over the same track
    script = [a] * 6 + [stranger] * 12
    pipeline = _pipeline_with_script(script, gallery, db)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = [pipeline(i, frame)[0] for i in range(len(script))]
    assert len({r.track_id for r in results}) == 1  # the IoU tracker kept the same track
    assert results[5].name == "Alice"
    assert all(r.status == "unknown" for r in results[7:])  # at most 1 frame of the old name
    assert db.today_list(T0.date()) == []  # nobody was checked in for Alice
    assert results[-1].closest == ("Alice", pytest.approx(0.0, abs=1e-5))


def test_registered_lookalike_who_inherits_the_track_switches_name_quickly():
    # Bob scores above the threshold against Alice too (0.6 >= 0.5), as two people do on the webcam,
    # but he is clearly closer to his own template: the track must not keep Alice's name
    a, b = np.eye(4, dtype=np.float32)[0], np.eye(4, dtype=np.float32)[1]
    bob_face = 0.6 * a + 0.8 * b
    gallery = InMemoryGallery("cosine", 0.5, min_margin=0.05)
    gallery.enroll("EMP001", "Alice", [a])
    gallery.enroll("EMP002", "Bob", [b])
    db = AttendanceDB()
    script = [a] * 6 + [bob_face] * 12
    pipeline = _pipeline_with_script(script, gallery, db)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = [pipeline(i, frame)[0] for i in range(len(script))]
    assert len({r.track_id for r in results}) == 1  # the IoU tracker kept the same track
    assert results[5].name == "Alice"
    assert all(r.name != "Alice" for r in results[7:])  # at most 1 frame of the old name
    assert results[-1].name == "Bob"
    assert [e for _, e in db.today_list(T0.date())] == ["EMP002"]  # Alice was never checked in


def test_one_bad_frame_keeps_the_name_and_the_checkin():
    a, other = np.eye(4, dtype=np.float32)[0], np.eye(4, dtype=np.float32)[2]
    gallery = InMemoryGallery("cosine", 0.5)
    gallery.enroll("EMP001", "Alice", [a])
    db = AttendanceDB()
    script = [a] * 5 + [other] + [a] * 6  # one frame where Alice turns her head
    pipeline = _pipeline_with_script(script, gallery, db)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = [pipeline(i, frame)[0] for i in range(len(script))]
    assert results[5].name == "Alice"  # tolerated, label does not drop
    assert [(e) for _, e in db.today_list(T0.date())] == ["EMP001"]


def test_database_file_uses_wal_so_writes_do_not_stall_the_video_thread(tmp_path):
    db = AttendanceDB(tmp_path / "smartattend.db")
    db.log_attendance("EMP001", timestamp=T0)
    assert db._query("PRAGMA journal_mode") == [("wal",)]
    assert db._query("PRAGMA synchronous") == [(1,)]  # NORMAL
    reader = sqlite3.connect(tmp_path / "smartattend.db")  # e.g. the History window, while the pipeline writes
    assert reader.execute("SELECT employee_id FROM attendance").fetchall() == [("EMP001",)]
    reader.close()
    db.close()


class ScoreScriptLiveness:
    """P(real) per frame from a list (the pipeline smooths it per track)."""

    threshold = 0.5

    def __init__(self, scores):
        self.scores = iter(scores)

    def check(self, face):
        score = next(self.scores)
        return LivenessResult(is_real=score >= self.threshold, score=score)


def test_newcomer_on_the_track_does_not_inherit_the_smoothed_liveness():
    # Alice is REAL for 8 frames, then a phone with a stranger's photo takes over her track. Her high
    # P(real) used to stay in the 10-frame average, so the phone looked REAL until frame 12.
    alice, stranger = np.eye(4, dtype=np.float32)[0], np.eye(4, dtype=np.float32)[2]
    gallery = InMemoryGallery("cosine", 0.5)
    gallery.enroll("EMP001", "Alice", [alice])
    script = [alice] * 8 + [stranger] * 6
    clock = iter(frames(len(script) + 5))
    crop = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
    pipeline = Pipeline(
        MovingDetector(crop), ScoreScriptLiveness([0.95] * 8 + [0.05] * 6), SwitchingEmbedder(script),
        DummyEmotion(), gallery, attendance=decider(), clock=lambda: next(clock), liveness_smooth_window=10,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = [pipeline(i, frame)[0] for i in range(len(script))]
    assert len({r.track_id for r in results}) == 1  # the IoU tracker kept the same track
    assert all(r.status != "spoof" for r in results[8:10])  # still averaged with Alice: 2 frames
    assert all(r.status == "spoof" for r in results[10:])  # track reset after switch_frames: raw score again
