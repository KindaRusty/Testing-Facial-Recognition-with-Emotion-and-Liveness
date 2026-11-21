"""Registration flow (issue #47): sample quality gates, capture timing, duplicate check, dialog and banner.

Headless (offscreen Qt) with fake faces and a fake clock: no webcam, no mediapipe.
"""

import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import QApplication  # noqa: E402

from smartattend.app import video_thread  # noqa: E402
from smartattend.app.dialogs import RegisterDialog  # noqa: E402
from smartattend.app.gallery import InMemoryGallery  # noqa: E402
from smartattend.app.main_window import MainWindow  # noqa: E402
from smartattend.app.pipeline import UNKNOWN, FaceResult  # noqa: E402
from smartattend.app.registration import (  # noqa: E402
    DwellTimer,
    RegistrationCapture,
    RegistrationSettings,
    check_registration_sample,
    laplacian_variance,
)
from smartattend.common.config import load_config  # noqa: E402
from smartattend.common.dummy import DummyEmbedder  # noqa: E402
from smartattend.common.interfaces import FACE_SIZE, LivenessResult  # noqa: E402

SETTINGS = RegistrationSettings(samples=8, min_det_score=0.8, min_sharpness=80.0, capture_seconds=3.0,
                                timeout_seconds=20.0)


class FakeCapture:
    """Minimal cv2.VideoCapture stand-in: n black frames, then stops."""

    def __init__(self, n_frames):
        self.n_frames = n_frames

    def isOpened(self):
        return True

    def set(self, prop, value):
        return True

    def read(self):
        if self.n_frames == 0:
            return False, None
        self.n_frames -= 1
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def release(self):
        pass


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def sharp_crop(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)


def blurry_crop(seed=0):
    return cv2.GaussianBlur(sharp_crop(seed), (31, 31), 10)


def face_result(crop=None, is_real=True, det_score=0.95, box=(100, 80, 120, 120)):
    crop = sharp_crop() if crop is None else crop
    return FaceResult(
        box=box,
        det_score=det_score,
        liveness=LivenessResult(is_real=is_real, score=0.95 if is_real else 0.05),
        name=UNKNOWN if is_real else None,
        face=crop,
        embedding=DummyEmbedder().embed(crop) if is_real else None,
    )


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


# ---- Quality gates -------------------------------------------------------------------------

def test_laplacian_variance_separates_sharp_from_blurry():
    assert laplacian_variance(sharp_crop()) > 80
    assert laplacian_variance(blurry_crop()) < 80


def test_good_sample_is_accepted():
    assert check_registration_sample(face_result(), 0.8, 80) is None


def test_blurry_sample_is_rejected():
    assert check_registration_sample(face_result(blurry_crop()), 0.8, 80) == "Too blurry - hold still"


def test_spoof_sample_is_rejected_even_when_sharp():
    hint = check_registration_sample(face_result(is_real=False), 0.8, 80)
    assert hint is not None and "SPOOF" in hint


def test_low_detector_score_is_rejected():
    assert check_registration_sample(face_result(det_score=0.79), 0.8, 80) is not None
    assert check_registration_sample(face_result(det_score=0.80), 0.8, 80) is None


# ---- Capture timing ------------------------------------------------------------------------

def test_capture_spreads_samples_over_the_capture_window():
    clock = FakeClock()
    capture = RegistrationCapture(SETTINGS, clock)
    gap = SETTINGS.capture_seconds / SETTINGS.samples
    capture.offer([face_result()])
    capture.offer([face_result()])  # same instant: too soon after the first sample
    assert len(capture.embeddings) == 1
    for _ in range(SETTINGS.samples - 1):
        clock.t += gap
        capture.offer([face_result()])
    assert capture.done and len(capture.embeddings) == SETTINGS.samples


def test_capture_skips_bad_frames_and_uses_the_largest_face():
    clock = FakeClock()
    capture = RegistrationCapture(SETTINGS, clock)
    assert capture.offer([]) == "No face - look at the camera"
    assert capture.offer([face_result(blurry_crop())]) == "Too blurry - hold still"
    assert capture.offer([face_result(is_real=False)]).startswith("Liveness")
    assert capture.embeddings == []
    # A small sharp face in the background must not be used when the big face is blurry
    small = face_result(box=(0, 0, 40, 40))
    big = face_result(blurry_crop(), box=(100, 80, 200, 200))
    assert capture.offer([small, big]) == "Too blurry - hold still"
    assert capture.embeddings == []


def test_capture_times_out_without_enough_good_samples():
    clock = FakeClock()
    capture = RegistrationCapture(SETTINGS, clock)
    capture.offer([face_result()])
    clock.t = SETTINGS.timeout_seconds + 1
    assert capture.timed_out and not capture.done


def test_settings_come_from_config():
    settings = RegistrationSettings.from_config(load_config())
    assert settings.samples == 8
    assert settings.min_det_score == pytest.approx(0.8)
    assert settings.min_sharpness == pytest.approx(80)


# ---- Gallery duplicate check ---------------------------------------------------------------

def test_find_duplicate():
    embedder = DummyEmbedder()
    gallery = InMemoryGallery("cosine", 0.45)
    assert gallery.find_duplicate([embedder.embed(sharp_crop(1))]) is None  # empty gallery
    gallery.enroll("EMP001", "John Smith", [embedder.embed(sharp_crop(1))])
    assert gallery.find_duplicate([embedder.embed(sharp_crop(1))]) == "EMP001"
    assert gallery.find_duplicate([embedder.embed(sharp_crop(2))]) is None
    assert gallery.find_duplicate([]) is None
    assert "EMP001" in gallery and "EMP002" not in gallery
    assert gallery.name_of("EMP001") == "John Smith" and gallery.name_of("EMP002") is None


def test_enroll_rejects_a_taken_id():
    gallery = InMemoryGallery()
    gallery.enroll("EMP001", "John Smith", [DummyEmbedder().embed(sharp_crop(1))])
    with pytest.raises(ValueError):
        gallery.enroll("EMP001", "Jane Doe", [DummyEmbedder().embed(sharp_crop(2))])


# ---- Dialog --------------------------------------------------------------------------------

def test_dialog_validates_before_capture(app):
    dialog = RegisterDialog(8, is_taken=lambda code: code == "EMP001")
    requested = []
    dialog.capture_requested.connect(lambda code, name: requested.append((code, name)))

    dialog.start_button.click()
    assert "full name" in dialog.error_label.text()
    dialog.name_edit.setText("  Jane   Doe ")
    dialog.start_button.click()
    assert "employee ID" in dialog.error_label.text()
    dialog.id_edit.setText("EMP001")
    dialog.start_button.click()
    assert "already registered" in dialog.error_label.text()
    assert requested == []

    dialog.id_edit.setText(" EMP002 ")
    dialog.start_button.click()
    assert requested == [("EMP002", "Jane Doe")]
    assert dialog.progress.text() == "0/8 photos"
    assert not dialog.id_edit.isEnabled() and not dialog.start_button.isEnabled()

    dialog.set_progress(3, 8, "Turn your head slightly left/right")
    assert dialog.progress.text() == "3/8 photos"
    dialog.capture_failed("Only 3/8 good photos")
    assert dialog.start_button.isEnabled() and dialog.progress.value() == 0


def test_closing_dialog_while_capturing_cancels(app):
    dialog = RegisterDialog(8, is_taken=lambda code: False)
    cancelled = []
    dialog.capture_cancelled.connect(lambda: cancelled.append(True))
    dialog.name_edit.setText("Jane Doe")
    dialog.id_edit.setText("EMP002")
    dialog.start_button.click()
    dialog.reject()
    assert cancelled == [True]


# ---- Main window: banner timing and the full flow ------------------------------------------

class FakePipeline:
    """Process function that carries a gallery, like Pipeline does."""

    def __init__(self, gallery):
        self.gallery = gallery

    def __call__(self, frame_idx, frame):
        return []


def blank_image():
    return video_thread.bgr_to_qimage(np.zeros((480, 640, 3), dtype=np.uint8))


def test_dwell_timer_ignores_short_gaps():
    timer = DwellTimer(2.0, grace_s=0.5)
    assert not timer.update(True, 0.0)
    assert not timer.update(False, 0.3)  # one missed detection
    assert timer.update(True, 2.0)
    assert not timer.update(False, 3.0)  # gone for 1 s: reset
    assert not timer.update(True, 3.1)


def test_banner_appears_only_after_two_seconds(app):
    window = MainWindow(load_config(), FakePipeline(InMemoryGallery()))
    clock = FakeClock()
    window.clock = clock
    for t in (0.0, 1.0, 1.9):
        clock.t = t
        window.on_frame(blank_image(), [face_result()], 10.0)
        assert window.banner.isHidden(), f"banner shown too early at t={t}"
    clock.t = 2.0
    window.on_frame(blank_image(), [face_result()], 10.0)
    assert not window.banner.isHidden()
    clock.t = 3.0
    window.on_frame(blank_image(), [], 10.0)  # person left
    assert window.banner.isHidden()
    window.close()


def test_spoof_face_never_triggers_banner(app):
    window = MainWindow(load_config(), FakePipeline(InMemoryGallery()))
    clock = FakeClock()
    window.clock = clock
    for t in (0.0, 1.0, 2.0, 3.0):
        clock.t = t
        window.on_frame(blank_image(), [face_result(is_real=False)], 10.0)
    assert window.banner.isHidden()
    window.close()


def _start_registration(window, code="EMP002", name="Jane Doe"):
    window.buttons["Register"].click()
    dialog = window.register_dialog
    assert dialog is not None
    dialog.name_edit.setText(name)
    dialog.id_edit.setText(code)
    dialog.start_button.click()
    assert window.video_thread._capture is not None
    return dialog


def test_register_flow_enrolls_the_new_person(app):
    gallery = InMemoryGallery()
    window = MainWindow(load_config(), FakePipeline(gallery))
    _start_registration(window)
    embeddings = [DummyEmbedder().embed(sharp_crop(5)) for _ in range(8)]
    window.video_thread.registration_done.emit(embeddings)
    assert "EMP002" in gallery and gallery.name_of("EMP002") == "Jane Doe"
    assert window.register_dialog is None  # dialog accepted and closed
    assert window.video_thread._capture is None
    window.close()


def test_duplicate_face_is_not_enrolled_unless_confirmed(app):
    embedder = DummyEmbedder()
    gallery = InMemoryGallery()
    gallery.enroll("EMP001", "John Smith", [embedder.embed(sharp_crop(1))])
    window = MainWindow(load_config(), FakePipeline(gallery))
    asked = []
    window.confirm_duplicate = lambda label: asked.append(label) or False

    dialog = _start_registration(window)
    window.video_thread.registration_done.emit([embedder.embed(sharp_crop(1))] * 8)
    assert asked == ["John Smith (EMP001)"]
    assert "EMP002" not in gallery
    assert "already registered as John Smith" in dialog.error_label.text()

    window.confirm_duplicate = lambda label: True  # user chooses "Register anyway"
    dialog.start_button.click()
    window.video_thread.registration_done.emit([embedder.embed(sharp_crop(1))] * 8)
    assert "EMP002" in gallery
    window.close()


def test_video_thread_collects_registration_samples(app, monkeypatch):
    """End to end through VideoThread.run() with a fake camera returning good faces."""
    # one camera with 12 frames; when it runs dry the thread reopens it once and gets an empty one
    cams = [FakeCapture(n_frames=12)]
    monkeypatch.setattr(video_thread.cv2, "VideoCapture", lambda i: cams.pop(0) if cams else FakeCapture(n_frames=0))
    monkeypatch.setattr(video_thread, "READ_RETRY_MS", 0)  # no waiting between the retries at the end
    thread = video_thread.VideoThread(0, lambda idx, frame: [face_result(sharp_crop(idx))])
    done, progress = [], []
    thread.registration_done.connect(done.append)
    thread.registration_progress.connect(lambda a, n, hint: progress.append(a))
    thread.start_registration(RegistrationSettings(samples=8, capture_seconds=0.0))
    thread.run()
    assert len(done) == 1 and len(done[0]) == 8
    assert progress == list(range(1, 8))  # 1/8 ... 7/8, then done
    assert thread._capture is None
