"""Unit tests for emotion trend analytics and dashboard (Issue #41)."""

import os
from datetime import date, datetime, timedelta
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import QApplication

from smartattend.app.attendance_db import AttendanceDB
from smartattend.app.dashboard import DashboardDialog
from smartattend.app.pipeline import FaceResult, Pipeline
from smartattend.common.interfaces import EmotionResult, LivenessResult
from smartattend.emotion.trends import (
    compute_mood_index,
    detect_negative_streak,
    get_daily_mood_trends,
    get_weekly_distribution,
)


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_compute_mood_index_values():
    """Verify formula: ((happy + surprise) - (angry + sad + fear + disgust)) / total * 100."""
    assert compute_mood_index({}) == 0.0

    # 100% positive
    assert compute_mood_index({"happy": 10, "surprise": 5}) == 100.0

    # 100% negative
    assert compute_mood_index({"sad": 4, "angry": 6}) == -100.0

    # Balanced
    assert compute_mood_index({"happy": 5, "sad": 5}) == 0.0

    # Neutral dilution
    # pos: 5, neg: 1, total: 10 -> (5 - 1) / 10 = +40%
    assert compute_mood_index({"happy": 5, "sad": 1, "neutral": 4}) == 40.0


def test_get_daily_mood_trends_and_distribution(tmp_path):
    """Verify 14-day aggregation and 7-day weekly breakdown from AttendanceDB."""
    db = AttendanceDB(tmp_path / "test.db")
    today = date(2026, 11, 7)

    # Insert events for EMP001
    dt_today = datetime(2026, 11, 7, 10, 0, 0)
    dt_yesterday = datetime(2026, 11, 6, 10, 0, 0)
    db.log_emotion("EMP001", "happy", 0.9, dt_today)
    db.log_emotion("EMP001", "happy", 0.8, dt_today)
    db.log_emotion("EMP001", "sad", 0.7, dt_yesterday)

    # Insert events for EMP002
    db.log_emotion("EMP002", "angry", 0.8, dt_today)

    trends = get_daily_mood_trends(db, employee_id="EMP001", days=14, reference_date=today)
    assert len(trends) == 14
    today_rec = next(t for t in trends if t["date"] == "2026-11-07")
    assert today_rec["mood_index"] == 100.0
    assert today_rec["total_logs"] == 2

    # Check weekly distribution
    dist = get_weekly_distribution(db, employee_id="EMP001", days=7, reference_date=today)
    assert set(dist.keys()) == {"angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"}
    assert dist["happy"] == 66.67
    assert dist["sad"] == 33.33
    db.close()


def test_detect_negative_streak(tmp_path):
    """Verify alert triggers when negative mood index persists >= 3 active days."""
    db = AttendanceDB(tmp_path / "test_streak.db")
    ref = date(2026, 11, 7)

    for i in range(3):
        dt = datetime.combine(ref - timedelta(days=i), datetime.min.time()) + timedelta(hours=10)
        db.log_emotion("EMP_STRESSED", "sad", 0.8, dt)
        db.log_emotion("EMP_STRESSED", "angry", 0.8, dt)

    alert, streak = detect_negative_streak(db, "EMP_STRESSED", streak_days=3, reference_date=ref)
    assert alert is True
    assert streak == 3

    # Add a positive day in the middle
    dt_pos = datetime.combine(ref, datetime.min.time()) + timedelta(hours=12)
    db.log_emotion("EMP_STRESSED", "happy", 0.9, dt_pos)
    db.log_emotion("EMP_STRESSED", "happy", 0.9, dt_pos)
    alert_break, _ = detect_negative_streak(db, "EMP_STRESSED", streak_days=3, reference_date=ref)
    assert alert_break is False
    db.close()


def test_pipeline_throttled_continuous_emotion_logging(tmp_path):
    """Verify Pipeline logs continuous emotion at most once per 10 seconds per person."""
    db = AttendanceDB(tmp_path / "test_pipe.db")
    pipe = Pipeline(
        detector=None,
        liveness=None,
        embedder=None,
        emotion=None,
        gallery=None,
        attendance_db=db,
    )

    t0 = datetime(2026, 11, 7, 10, 0, 0)
    face_res = FaceResult(
        box=(0, 0, 50, 50),
        det_score=0.9,
        liveness=LivenessResult(is_real=True, score=0.95),
        name="Alice",
        employee_id="EMP001",
        match_score=0.85,
        emotion=EmotionResult(label="happy", probs=np.array([0, 0, 0, 0.9, 0, 0, 0.1])),
    )

    # 1. First frame at t0 -> should log
    pipe._log_continuous_emotion(face_res, t0)
    logs = db.get_emotion_logs("EMP001")
    assert len(logs) == 1
    assert logs[0][2] == "happy"

    # 2. Second frame at t0 + 3s -> should be throttled (not logged)
    pipe._log_continuous_emotion(face_res, t0 + timedelta(seconds=3))
    assert len(db.get_emotion_logs("EMP001")) == 1

    # 3. Third frame at t0 + 11s -> should log
    pipe._log_continuous_emotion(face_res, t0 + timedelta(seconds=11))
    assert len(db.get_emotion_logs("EMP001")) == 2
    db.close()


def test_dashboard_dialog_renders(qapp, tmp_path):
    """Verify DashboardDialog builds, switches views, and renders canvas without exception."""
    db = AttendanceDB(tmp_path / "test_gui.db")
    db.log_emotion("EMP001", "happy", 0.9, datetime(2026, 11, 7, 10, 0))
    db.log_emotion("EMP002", "sad", 0.9, datetime(2026, 11, 7, 10, 0))

    dialog = DashboardDialog(db)
    assert dialog.employee_combo.count() >= 2

    # Switch to EMP001
    idx = dialog.employee_combo.findData("EMP001")
    if idx >= 0:
        dialog.employee_combo.setCurrentIndex(idx)
    assert dialog.alert_banner.isHidden()

    dialog.close()
    db.close()
