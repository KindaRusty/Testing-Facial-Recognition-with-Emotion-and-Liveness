"""GUI skeleton tests. Run headless (offscreen Qt platform) with a fake camera, so no webcam is needed."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import QApplication  # noqa: E402

from smartattend.app import video_thread  # noqa: E402
from smartattend.app.main_window import BUTTON_NAMES, MainWindow  # noqa: E402
from smartattend.app.pipeline import UNKNOWN, FaceResult  # noqa: E402
from smartattend.common.config import load_config  # noqa: E402
from smartattend.common.dummy import DummyEmotion  # noqa: E402
from smartattend.common.interfaces import LivenessResult  # noqa: E402


class FakeCapture:
    """Stands in for cv2.VideoCapture: returns a fixed number of blue frames, then stops."""

    def __init__(self, index, n_frames=5, opened=True):
        self.n_frames = n_frames
        self.opened = opened

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        return True

    def read(self):
        if self.n_frames == 0:
            return False, None
        self.n_frames -= 1
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[..., 0] = 255  # BGR blue
        return True, frame

    def release(self):
        pass


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_bgr_to_qimage_converts_colours(app):
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    frame[..., 2] = 255  # BGR red
    image = video_thread.bgr_to_qimage(frame)
    assert (image.width(), image.height()) == (6, 4)
    colour = image.pixelColor(0, 0)
    assert (colour.red(), colour.green(), colour.blue()) == (255, 0, 0)


def test_video_thread_emits_frames_and_results(app, monkeypatch):
    monkeypatch.setattr(video_thread.cv2, "VideoCapture", FakeCapture)
    calls = []

    def process(frame_idx, frame):
        calls.append(frame_idx)
        return [f"face-{frame_idx}"]

    thread = video_thread.VideoThread(0, process)
    received, errors = [], []
    thread.frame_ready.connect(lambda image, results, fps: received.append((image.size(), results, fps)))
    thread.error.connect(errors.append)
    thread.run()  # call run() directly so signals are delivered synchronously

    assert calls == [0, 1, 2, 3, 4]
    assert [r[1] for r in received] == [[f"face-{i}"] for i in range(5)]
    assert received[0][0].width() == 640
    assert all(fps > 0 for _, _, fps in received)
    assert errors == ["Camera stopped sending frames."]


def test_video_thread_reports_closed_camera(app, monkeypatch):
    monkeypatch.setattr(video_thread.cv2, "VideoCapture", lambda i: FakeCapture(i, opened=False))
    thread = video_thread.VideoThread(3)
    errors = []
    thread.error.connect(errors.append)
    thread.run()
    assert len(errors) == 1 and "camera 3" in errors[0]


def test_main_window_layout_and_frame_update(app):
    window = MainWindow(load_config())
    assert tuple(window.buttons) == BUTTON_NAMES
    assert window.banner.isHidden()

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    window.on_frame(video_thread.bgr_to_qimage(frame), [], 14.24)
    assert window.fps_label.text() == "FPS 14.2"
    assert not window.video_label.pixmap().isNull()

    window.on_error("Cannot open camera 0.")
    assert window.video_label.text() == "Cannot open camera 0."
    window.close()


def test_main_window_draws_pipeline_results(app):
    window = MainWindow(load_config())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    image = video_thread.bgr_to_qimage(frame)
    unknown = FaceResult(
        box=(100, 100, 120, 120),
        det_score=0.95,
        liveness=LivenessResult(is_real=True, score=0.99),
        name=UNKNOWN,
        emotion=DummyEmotion().predict(frame),
    )
    window.on_frame(image, [unknown], 10.0)
    assert window.name_label.text() == UNKNOWN
    assert window.liveness_label.text() == "Liveness: REAL (0.99)"
    assert window.emotion_label.text() == "Emotion: neutral (1.00)"
    assert window.banner.isHidden()  # banner waits for unknown_banner_seconds (tests/test_registration.py)
    edge = image.pixelColor(100, 160)  # left edge of the box is drawn in the "unknown" colour
    assert (edge.red(), edge.green(), edge.blue()) == (255, 193, 7)
    assert window.id_label.text() == ""  # nobody registered: no closest person

    # Below the threshold: still show who is closest and how close, to tune the threshold on screen
    near_miss = FaceResult(box=(100, 100, 120, 120), det_score=0.95, liveness=LivenessResult(True, 0.99),
                           name=UNKNOWN, match_score=0.41, closest_name="Kien")
    window.on_frame(video_thread.bgr_to_qimage(frame), [near_miss], 10.0)
    assert window.name_label.text() == UNKNOWN
    assert window.id_label.text() == "Closest: Kien  (0.41)"

    spoof = FaceResult(box=(100, 100, 120, 120), det_score=0.95, liveness=LivenessResult(False, 0.1))
    window.on_frame(video_thread.bgr_to_qimage(frame), [spoof], 10.0)
    assert window.name_label.text() == "SPOOF - not recognised"
    assert window.banner.isHidden()

    window.on_frame(video_thread.bgr_to_qimage(frame), [], 10.0)
    assert window.name_label.text() == "No face"
    window.close()


def test_main_window_shows_checkin_and_today_list(app):
    from datetime import datetime

    from smartattend.app.attendance_db import AttendanceDB
    from smartattend.app.face_gallery import FaceGallery
    from smartattend.common.dummy import DummyEmbedder

    class FakePipeline:
        def __init__(self):
            self.gallery = FaceGallery()
            self.attendance_db = AttendanceDB()

        def __call__(self, frame_idx, frame):
            return []

    pipeline = FakePipeline()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pipeline.gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(frame[:112, :112])])
    window = MainWindow(load_config(), pipeline)
    assert window.today_label.text() == "Today (0):"

    now = datetime.now().replace(microsecond=0)
    pipeline.attendance_db.log_attendance("EMP001", timestamp=now)  # what the pipeline does on a check-in
    known = FaceResult(
        box=(100, 100, 120, 120), det_score=0.95, liveness=LivenessResult(True, 0.97), name="John Smith",
        employee_id="EMP001", match_score=0.9, emotion=DummyEmotion().predict(frame), track_id=1,
        checked_in_at=now, new_checkin=True,
    )
    window.on_frame(video_thread.bgr_to_qimage(frame), [known], 10.0)
    assert window.status_label.text() == f"✅ Checked in at {now:%H:%M}"
    assert window.today_label.text() == "Today (1):"
    assert window.today_list.item(0).text() == f"{now:%H:%M}  John Smith"
    window.close()


def test_main_window_shows_model_loader_warnings(app):
    class WarnedPipeline:
        warnings = ["Liveness: weights not found (weights/liveness/mobilenetv3_best.pth) - using the DUMMY model"]

        def __call__(self, frame_idx, frame):
            return []

    window = MainWindow(load_config(), WarnedPipeline())
    assert not window.model_warning.isHidden()
    assert "Liveness" in window.model_warning.text()
    window.close()

    assert MainWindow(load_config()).model_warning.isHidden()  # no warnings, no bar


def test_main_window_warns_about_registrations_from_another_model(app, tmp_path):
    from smartattend.app.face_gallery import FaceGallery
    from smartattend.common.dummy import DummyEmbedder

    db = tmp_path / "smartattend.db"
    emb = DummyEmbedder().embed(np.zeros((112, 112, 3), dtype=np.uint8))
    FaceGallery(db, model_tag="dummy").enroll("EMP001", "John Smith", [emb])

    class FakePipeline:
        def __init__(self):
            self.gallery = FaceGallery(db, model_tag="softmax_best.pth:abc")
            self.warnings = ["Liveness: weights not found - using the DUMMY model"]

        def __call__(self, frame_idx, frame):
            return []

    pipeline = FakePipeline()
    window = MainWindow(load_config(), pipeline)
    assert not window.model_warning.isHidden()
    assert "Liveness" in window.model_warning.text() and "EMP001" in window.model_warning.text()

    pipeline.gallery.enroll("EMP001", "John Smith", [emb])  # registered again with the current model
    window.refresh_warnings()
    assert "EMP001" not in window.model_warning.text() and "Liveness" in window.model_warning.text()
    window.close()
