"""GUI skeleton tests. Run headless (offscreen Qt platform) with a fake camera, so no webcam is needed."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import QApplication  # noqa: E402

from smartattend.app import video_thread  # noqa: E402
from smartattend.app.main_window import BUTTON_NAMES, MainWindow  # noqa: E402
from smartattend.app.overlay import BADGE_STYLES, load_emotion_icons  # noqa: E402
from smartattend.app.pipeline import UNKNOWN, FaceResult  # noqa: E402
from smartattend.common.config import load_config  # noqa: E402
from smartattend.common.dummy import DummyEmotion  # noqa: E402
from smartattend.common.interfaces import EMOTION_LABELS, EmotionResult, LivenessResult  # noqa: E402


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


@pytest.fixture
def fast_retries(monkeypatch):
    """No sleeping between failed camera reads, and give up after 2 of them."""
    monkeypatch.setattr(video_thread, "READ_RETRY_MS", 0)
    monkeypatch.setattr(video_thread, "MAX_READ_FAILURES", 2)


def cameras(*caps):
    """VideoCapture stand-in that hands out the given fakes in order (the second one is the reopen)."""
    queue = list(caps)
    return lambda index: queue.pop(0) if queue else FakeCapture(index, opened=False)


def test_video_thread_emits_frames_and_results(app, monkeypatch, fast_retries):
    monkeypatch.setattr(video_thread.cv2, "VideoCapture", cameras(FakeCapture(0)))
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


def test_closing_while_the_camera_opens_ends_the_thread(app, monkeypatch):
    """Regression: stop() during a slow camera open was overwritten by the loop's own start flag,
    so the thread ran forever and closing the window froze the app."""
    thread = video_thread.VideoThread(0, lambda idx, frame: [idx])

    def slow_open(index):
        thread.stop()  # the user closes the window while VideoCapture() is still busy
        return FakeCapture(index, n_frames=1000)

    monkeypatch.setattr(video_thread.cv2, "VideoCapture", slow_open)
    received = []
    thread.frame_ready.connect(lambda image, results, fps: received.append(results))
    thread.run()
    assert received == []  # no frame processed after the stop


class StuckCapture(FakeCapture):
    """A camera whose read() blocks until it is released (a hung driver)."""

    def __init__(self, index):
        super().__init__(index)
        import threading

        self.released = threading.Event()

    def read(self):
        self.released.wait(10)
        return False, None

    def release(self):
        self.released.set()


def test_stop_does_not_hang_on_a_stuck_camera(app, monkeypatch):
    import time

    stuck = StuckCapture(0)
    monkeypatch.setattr(video_thread.cv2, "VideoCapture", lambda index: stuck)
    thread = video_thread.VideoThread(0, lambda idx, frame: [idx])
    thread.start()
    deadline = time.time() + 5
    while thread._cap is None and time.time() < deadline:
        time.sleep(0.01)
    t0 = time.time()
    thread.stop(wait_ms=300)
    assert thread.isFinished()
    assert stuck.released.is_set()  # released from outside, which unblocked read()
    assert time.time() - t0 < 3


def test_video_thread_reports_that_the_camera_is_opening(app, monkeypatch):
    monkeypatch.setattr(video_thread.cv2, "VideoCapture", lambda i: FakeCapture(i, opened=False))
    thread = video_thread.VideoThread(2)
    statuses = []
    thread.status.connect(statuses.append)
    thread.run()
    assert statuses == ["Opening camera 2 ..."]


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
    assert window.liveness_label.text() == "REAL (0.99)"
    assert window.emotion_label.text() == "Neutral (1.00)"
    assert window.banner.isHidden()  # banner waits for unknown_banner_seconds (tests/test_registration.py)
    edge = image.pixelColor(100, 160)  # left edge of the box is drawn in the "unknown" colour
    assert (edge.red(), edge.green(), edge.blue()) == (255, 193, 7)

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
    from smartattend.app.gallery import InMemoryGallery
    from smartattend.common.dummy import DummyEmbedder

    class FakePipeline:
        def __init__(self):
            self.gallery = InMemoryGallery()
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


# ---- Side panel (issue #50) ------------------------------------------------------------------

def test_every_emotion_has_an_icon(app):
    icons = load_emotion_icons(size=36)
    assert set(icons) == set(EMOTION_LABELS)  # assets/emotions/<label>.png for all 7 labels
    assert all((icon.width(), icon.height()) == (36, 36) for icon in icons.values())


def test_side_panel_badge_and_emotion_icon_follow_the_face(app):
    window = MainWindow(load_config())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    probs = np.full(len(EMOTION_LABELS), 0.05, dtype=np.float32)
    probs[EMOTION_LABELS.index("happy")] = 0.70
    happy = EmotionResult("happy", probs)
    known = FaceResult(
        box=(100, 100, 120, 120), det_score=0.95, liveness=LivenessResult(True, 0.96), name="John Smith",
        employee_id="EMP001", match_score=0.87, emotion=happy, track_id=1,
    )

    window.on_frame(video_thread.bgr_to_qimage(frame), [known], 10.0)
    assert window.name_label.text() == "John Smith"
    assert window.id_label.text() == "ID: EMP001  (0.87)"
    assert window.liveness_label.text() == "REAL (0.96)"
    assert window.liveness_label.styleSheet() == BADGE_STYLES["real"]
    assert window.emotion_label.text() == "Happy (0.70)"
    icon = window.emotion_icon.pixmap()
    assert icon is not None and not icon.isNull()
    assert icon.toImage() == window.emotion_icons["happy"].toImage()

    spoof = FaceResult(box=(100, 100, 120, 120), det_score=0.95, liveness=LivenessResult(False, 0.12))
    window.on_frame(video_thread.bgr_to_qimage(frame), [spoof], 10.0)
    assert window.liveness_label.text() == "SPOOF (0.12)"
    assert window.liveness_label.styleSheet() == BADGE_STYLES["spoof"]
    assert window.emotion_label.text() == "Emotion: --"  # SPOOF stops before emotion
    assert window.emotion_icon.pixmap() is None or window.emotion_icon.pixmap().isNull()

    window.on_frame(video_thread.bgr_to_qimage(frame), [], 10.0)
    assert window.liveness_label.text() == "Liveness: --"
    assert window.liveness_label.styleSheet() == BADGE_STYLES["none"]
    window.close()


def test_box_colours_known_unknown_spoof(app):
    """Green = employee + REAL, yellow = unknown, red = SPOOF (left edge of each box)."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    image = video_thread.bgr_to_qimage(frame)
    faces = [
        FaceResult(box=(20, 100, 100, 100), det_score=0.9, liveness=LivenessResult(True, 0.9), name="A",
                   employee_id="EMP001", match_score=0.8),
        FaceResult(box=(240, 100, 100, 100), det_score=0.9, liveness=LivenessResult(True, 0.9), name=UNKNOWN),
        FaceResult(box=(460, 100, 100, 100), det_score=0.9, liveness=LivenessResult(False, 0.1)),
    ]
    window = MainWindow(load_config())
    window.on_frame(image, faces, 10.0)
    colours = [image.pixelColor(x, 150) for x in (20, 240, 460)]
    assert [(c.red(), c.green(), c.blue()) for c in colours] == [(76, 175, 80), (255, 193, 7), (244, 67, 54)]
    window.close()


def test_caption_bar_fits_a_long_name_and_emotion(app):
    from PyQt5.QtGui import QPainter

    from smartattend.app.overlay import CAPTION_HEIGHT, CAPTION_PADDING, caption, draw_faces

    frame = np.zeros((480, 1000, 3), dtype=np.uint8)
    image = video_thread.bgr_to_qimage(frame)
    probs = np.eye(len(EMOTION_LABELS), dtype=np.float32)[EMOTION_LABELS.index("surprise")]
    face = FaceResult(box=(20, 100, 100, 100), det_score=0.9, liveness=LivenessResult(True, 0.9),
                      name="Alexandra Montgomery", employee_id="EMP042", match_score=0.8,
                      emotion=EmotionResult("surprise", probs))
    painter = QPainter(image)
    text_width = painter.fontMetrics().horizontalAdvance(caption(face))
    painter.end()
    assert text_width > 160  # wider than the old fixed bar

    draw_faces(image, [face])
    right_end = 20 + text_width + 2 * CAPTION_PADDING - 2
    colour = image.pixelColor(right_end, 100 - CAPTION_HEIGHT // 2)
    assert (colour.red(), colour.green(), colour.blue()) == (76, 175, 80)  # still inside the green bar


class DroppingCapture(FakeCapture):
    """A webcam that fails one read out of three but keeps going."""

    def __init__(self, index, n_frames=6):
        super().__init__(index, n_frames)
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.reads % 3 == 0 and self.n_frames:
            return False, None
        return super().read()


def test_video_thread_rides_out_dropped_frames(app, monkeypatch, fast_retries):
    monkeypatch.setattr(video_thread.cv2, "VideoCapture", cameras(DroppingCapture(0, n_frames=6)))
    thread = video_thread.VideoThread(0, lambda idx, frame: [idx])
    received = []
    thread.frame_ready.connect(lambda image, results, fps: received.append(results))
    thread.run()
    assert received == [[i] for i in range(6)]  # every frame arrives despite the dropped reads


def test_video_thread_reopens_a_camera_that_stopped(app, monkeypatch, fast_retries):
    monkeypatch.setattr(video_thread.cv2, "VideoCapture", cameras(FakeCapture(0, n_frames=2), FakeCapture(0, n_frames=3)))
    thread = video_thread.VideoThread(0, lambda idx, frame: [idx])
    received, errors = [], []
    thread.frame_ready.connect(lambda image, results, fps: received.append(results))
    thread.error.connect(errors.append)
    thread.run()
    assert received == [[i] for i in range(5)]  # 2 frames, reopen, 3 more
    assert errors == ["Camera stopped sending frames."]


def test_one_failing_frame_does_not_stop_the_video(app, monkeypatch, fast_retries):
    monkeypatch.setattr(video_thread.cv2, "VideoCapture", cameras(FakeCapture(0, n_frames=5)))

    def process(frame_idx, frame):
        if frame_idx == 1:
            raise RuntimeError("database is locked")
        return [frame_idx]

    thread = video_thread.VideoThread(0, process)
    received, errors = [], []
    thread.frame_ready.connect(lambda image, results, fps: received.append(results))
    thread.error.connect(errors.append)
    thread.run()
    assert received == [[0], [], [2], [3], [4]]  # the bad frame is shown without results
    assert errors == ["Camera stopped sending frames."]  # no processing error: the video went on


def test_video_thread_gives_up_when_every_frame_fails(app, monkeypatch, fast_retries):
    monkeypatch.setattr(video_thread, "MAX_PROCESS_ERRORS", 3)
    monkeypatch.setattr(video_thread.cv2, "VideoCapture", cameras(FakeCapture(0, n_frames=10)))

    def process(frame_idx, frame):
        raise RuntimeError("model broken")

    thread = video_thread.VideoThread(0, process)
    received, errors = [], []
    thread.frame_ready.connect(lambda image, results, fps: received.append(results))
    thread.error.connect(errors.append)
    thread.run()
    assert received == [[], []]  # frames 0 and 1; the 3rd failure in a row stops the loop
    assert len(errors) == 1 and errors[0].startswith("Processing error on every frame")


# ---- Score vs threshold on screen, Settings dialog (live threshold) ----------------------------

def _real_face(**kwargs):
    return FaceResult(box=(100, 100, 120, 120), det_score=0.95, liveness=LivenessResult(True, 0.96), **kwargs)


def test_caption_and_panel_show_score_against_threshold(app):
    from smartattend.app.overlay import caption

    known = _real_face(name="Kien", employee_id="1", match_score=0.63, threshold=0.60, closest=("Kien", 0.63))
    stranger = _real_face(name=UNKNOWN, closest=("Kien", 0.52), threshold=0.60)
    # Box caption: name | emotion | type | confidence, no "≥ threshold" (the side panel keeps it)
    assert caption(known) == "Kien | REAL | 0.63"
    assert caption(stranger) == f"{UNKNOWN} | REAL"  # a stranger has no confidence of being anyone
    emotion = EmotionResult("neutral", np.eye(len(EMOTION_LABELS), dtype=np.float32)[EMOTION_LABELS.index("neutral")])
    assert caption(_real_face(name="Kien", employee_id="1", match_score=0.71, emotion=emotion)) == \
        "Kien | neutral | REAL | 0.71"

    window = MainWindow(load_config())
    frame = video_thread.bgr_to_qimage(np.zeros((480, 640, 3), dtype=np.uint8))
    window.on_frame(frame, [known], 10.0)
    assert window.id_label.text() == "ID: 1  (0.63 ≥ 0.60)"
    window.on_frame(video_thread.bgr_to_qimage(np.zeros((480, 640, 3), dtype=np.uint8)), [stranger], 10.0)
    assert window.id_label.text() == "Closest: Kien 0.52 < 0.60"
    window.close()


def test_pipeline_reports_the_live_threshold():
    from smartattend.app.gallery import InMemoryGallery
    from smartattend.app.pipeline import Pipeline
    from smartattend.common.dummy import DummyEmbedder, DummyLiveness
    from smartattend.common.interfaces import FACE_SIZE, DetectedFace

    crop = np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)

    class OneFace:
        def detect(self, frame):
            return [DetectedFace(box=(10, 10, 100, 100), face=crop, score=0.95)]

    gallery = InMemoryGallery("cosine", 0.60)
    gallery.enroll("1", "Kien", [DummyEmbedder().embed(crop)])
    pipeline = Pipeline(OneFace(), DummyLiveness(), DummyEmbedder(), DummyEmotion(), gallery)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert pipeline(0, frame)[0].threshold == pytest.approx(0.60)
    gallery.set_threshold(0.99)
    assert gallery.threshold == pytest.approx(0.99)
    assert pipeline(1, frame)[0].threshold == pytest.approx(0.99)


def test_threshold_is_saved_when_a_formatter_moved_the_value_to_the_next_line(tmp_path):
    from smartattend.app.dialogs import write_recognition_threshold

    config = tmp_path / "config.yaml"
    config.write_text(
        "recognition:\n"
        "  threshold:\n"
        "    0.50 # long comment\n"
        "  norm_threshold: 3.75 # z\n"
        "liveness:\n"
        "  threshold: 0.50\n",
        encoding="utf-8",
    )
    write_recognition_threshold(config, 0.61)
    write_recognition_threshold(config, 4.2, "norm_threshold")
    cfg = load_config(config)
    assert cfg["recognition"]["threshold"] == pytest.approx(0.61)
    assert cfg["recognition"]["norm_threshold"] == pytest.approx(4.2)
    assert cfg["liveness"]["threshold"] == pytest.approx(0.50)
    assert "# long comment" in config.read_text(encoding="utf-8")


def test_settings_dialog_edits_the_as_norm_threshold(app, tmp_path):
    from smartattend.app.dialogs import SettingsDialog
    from smartattend.app.gallery import InMemoryGallery
    from smartattend.common.config import DEFAULT_CONFIG

    config = tmp_path / "config.yaml"
    config.write_text(DEFAULT_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    cohort = np.eye(4, dtype=np.float32)
    gallery = InMemoryGallery("cosine", 3.75, cohort=cohort, cohort_k=2)
    dialog = SettingsDialog(gallery, config)
    dialog.threshold_spin.setValue(5.5)  # outside the 0-1 cosine range
    assert gallery.threshold == pytest.approx(5.5)
    dialog.save()
    cfg = load_config(config)
    assert cfg["recognition"]["norm_threshold"] == pytest.approx(5.5)
    assert cfg["recognition"]["threshold"] == load_config()["recognition"]["threshold"]  # plain one untouched
    assert "norm_threshold" in dialog.status_label.text()
    dialog.close()


def test_settings_dialog_applies_the_threshold_live_and_saves_it(app, tmp_path):
    from smartattend.app.dialogs import SettingsDialog
    from smartattend.app.gallery import InMemoryGallery
    from smartattend.common.config import DEFAULT_CONFIG

    config = tmp_path / "config.yaml"
    config.write_text(DEFAULT_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    gallery = InMemoryGallery("cosine", 0.60)
    gallery.enroll("1", "Kien", [np.eye(4, dtype=np.float32)[0]])
    dialog = SettingsDialog(gallery, config)
    assert "Only 1 person is registered" in dialog.hint_label.text()

    dialog.threshold_spin.setValue(0.72)
    assert gallery.threshold == pytest.approx(0.72)  # live, before saving
    dialog.save()
    cfg = load_config(config)
    assert cfg["recognition"]["threshold"] == pytest.approx(0.72)
    assert cfg["liveness"]["threshold"] == load_config()["liveness"]["threshold"]  # the other threshold is untouched
    before, after = DEFAULT_CONFIG.read_text(encoding="utf-8"), config.read_text(encoding="utf-8")
    assert len(before.splitlines()) == len(after.splitlines())  # comments kept, one line changed

    dialog.reset_button.click()
    assert gallery.threshold == pytest.approx(0.60)
    dialog.close()


def test_settings_button_opens_the_dialog(app, monkeypatch):
    from smartattend.app import main_window

    opened = []
    monkeypatch.setattr(main_window.SettingsDialog, "exec_", lambda self: opened.append(self.gallery))

    class WithGallery:
        def __init__(self):
            from smartattend.app.gallery import InMemoryGallery
            self.gallery = InMemoryGallery("cosine", 0.6)

        def __call__(self, frame_idx, frame):
            return []

    pipeline = WithGallery()
    window = MainWindow(load_config(), pipeline)
    window.buttons["Settings"].click()
    assert opened == [pipeline.gallery]
    window.close()
