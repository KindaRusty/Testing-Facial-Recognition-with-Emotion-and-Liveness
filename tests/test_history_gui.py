"""History / Export-report windows and the red security alert panel (#53). Headless Qt, no camera."""

import os
from datetime import date, datetime, timedelta

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")

import pandas as pd  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from smartattend.app import video_thread  # noqa: E402
from smartattend.app.alerts import SecurityAlert  # noqa: E402
from smartattend.app.attendance_db import AttendanceDB  # noqa: E402
from smartattend.app.gallery import InMemoryGallery  # noqa: E402
from smartattend.app.history import ExportReportDialog, HistoryDialog  # noqa: E402
from smartattend.app.main_window import MainWindow  # noqa: E402
from smartattend.app.overlay import caption  # noqa: E402
from smartattend.app.pipeline import UNKNOWN, FaceResult  # noqa: E402
from smartattend.common.config import load_config  # noqa: E402
from smartattend.common.dummy import DummyEmotion  # noqa: E402
from smartattend.common.interfaces import FACE_SIZE, LivenessResult  # noqa: E402

TODAY = date(2026, 11, 19)
NOW = datetime(2026, 11, 19, 8, 55, 0)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def db(tmp_path):
    db = AttendanceDB()
    db.log_attendance("EMP001", 0.9, 0.97, "happy", timestamp=NOW)
    db.log_attendance("EMP002", 0.8, 0.95, "neutral", timestamp=NOW - timedelta(days=3, minutes=-20))  # 09:15
    snapshot = tmp_path / "visitor.jpg"
    import cv2

    cv2.imwrite(str(snapshot), np.full((60, 60, 3), 200, dtype=np.uint8))
    db.log_unknown(1, "unknown", snapshot, timestamp=NOW + timedelta(minutes=1))
    db.log_unknown(2, "spoof_attempt", None, timestamp=NOW + timedelta(minutes=2))
    return db


def test_history_lists_checkins_and_security_events(app, db):
    names = {"EMP001": "John Smith"}.get
    dialog = HistoryDialog(db, names, days=7, today=TODAY)
    assert dialog.attendance_table.rowCount() == 2
    assert dialog.attendance_table.item(0, 2).text() == "John Smith"  # newest first
    assert dialog.security_table.rowCount() == 2
    assert dialog.security_table.item(0, 1).text() == "Spoof attempt"
    assert "1 unknown-visitor alerts" in dialog.summary_label.text()

    dialog.security_table.selectRow(1)  # the visitor, which has a snapshot
    assert dialog.snapshot_label.pixmap() is not None and not dialog.snapshot_label.pixmap().isNull()
    dialog.security_table.selectRow(0)
    assert dialog.snapshot_label.text() == "No snapshot saved"

    dialog.from_edit.setDate(dialog.to_edit.date())  # today only
    dialog.refresh()
    assert dialog.attendance_table.rowCount() == 1


def test_export_dialog_writes_the_workbook(app, db, tmp_path):
    dialog = ExportReportDialog(db, lambda: {"EMP001": "John Smith", "EMP002": "Jane Doe"}, "09:00",
                                output_dir=tmp_path, today=TODAY)
    target = tmp_path / "report.xlsx"
    dialog.choose_path = lambda suggested: str(target)
    dialog.export_button.click()
    assert dialog.exported_path == target and target.exists()
    book = pd.read_excel(target, sheet_name=None)
    assert book["Attendance"]["Late"].tolist() == ["Yes", "No"]  # EMP002 09:15 on the 16th, EMP001 08:55 today
    assert "Saved report.xlsx" in dialog.result_label.text()


def test_export_dialog_cancelled_writes_nothing(app, db, tmp_path):
    dialog = ExportReportDialog(db, dict, output_dir=tmp_path, today=TODAY)
    dialog.choose_path = lambda suggested: ""
    dialog.export_button.click()
    assert dialog.exported_path is None and list(tmp_path.glob("*.xlsx")) == []


def _face(**kwargs):
    face = np.full((FACE_SIZE, FACE_SIZE, 3), 90, dtype=np.uint8)
    defaults = dict(box=(100, 100, 120, 120), det_score=0.95, liveness=LivenessResult(True, 0.9), name=UNKNOWN,
                    emotion=DummyEmotion().predict(face), face=face, track_id=1)
    return FaceResult(**{**defaults, **kwargs})


def test_alert_panel_shows_visitor_and_spoof_alerts(app):
    window = MainWindow(load_config())
    frame = video_thread.bgr_to_qimage(np.zeros((480, 640, 3), dtype=np.uint8))
    assert window.alert_panel.isHidden()

    visitor = _face(visitor_key=3, alert=SecurityAlert("unknown", 3, NOW, 1, new_visitor=True))
    window.on_frame(frame, [visitor], 10.0)
    assert not window.alert_panel.isHidden()
    assert "Unknown visitor #3" in window.alert_text.text() and "new visitor" in window.alert_text.text()
    assert not window.alert_thumb.pixmap().isNull()
    assert window.name_label.text() == f"{UNKNOWN} - visitor #3"

    window.hide_alert()
    assert window.alert_panel.isHidden()

    spoof = _face(liveness=LivenessResult(False, 0.1), name=None, emotion=None,
                  alert=SecurityAlert("spoof_attempt", 4, NOW, 1))
    window.on_frame(frame, [spoof], 10.0)
    assert "Spoof attempt blocked" in window.alert_text.text()
    window.close()


def test_frames_without_alert_keep_the_panel_until_it_times_out(app):
    window = MainWindow(load_config())
    frame = video_thread.bgr_to_qimage(np.zeros((480, 640, 3), dtype=np.uint8))
    window.on_frame(frame, [_face(alert=SecurityAlert("unknown", 1, NOW, 1))], 10.0)
    window.on_frame(frame, [_face(visitor_key=1)], 10.0)
    assert not window.alert_panel.isHidden()
    assert window._alert_timer.isActive()
    window.close()


def test_caption_names_the_visitor():
    label = _face().emotion.label  # name | emotion | type (a stranger has no confidence)
    assert caption(_face(visitor_key=5)) == f"Visitor #5 | {label} | REAL"
    assert caption(_face()) == f"{UNKNOWN} | {label} | REAL"


def test_history_and_export_buttons_open_their_dialogs(app, db, monkeypatch):
    class FakePipeline:
        def __init__(self):
            self.gallery = InMemoryGallery()
            self.attendance_db = db

        def __call__(self, frame_idx, frame):
            return []

    opened = []
    monkeypatch.setattr(HistoryDialog, "exec_", lambda self: opened.append(type(self).__name__))
    monkeypatch.setattr(ExportReportDialog, "exec_", lambda self: opened.append(type(self).__name__))
    window = MainWindow(load_config(), FakePipeline())
    window.buttons["History"].click()
    window.buttons["Export report"].click()
    assert opened == ["HistoryDialog", "ExportReportDialog"]
    window.close()


def test_buttons_without_a_database_show_a_message(app):
    window = MainWindow(load_config())  # no pipeline -> no database
    window.buttons["History"].click()
    assert "no attendance database" in window.statusBar().currentMessage()
    window.close()
