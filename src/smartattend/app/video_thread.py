"""Webcam capture thread: reads frames, runs the processing step, emits results to the GUI.

All camera I/O and model inference happen here, never in the GUI thread, so the
window stays responsive even when a model is slow.

Registration mode (issue #47, TV4 plan section 4.4): while a RegistrationCapture is
active, every processed frame is also offered to it; good samples (detector score,
sharpness, liveness REAL) are collected until `samples` embeddings are in hand.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from .pipeline import FaceResult

logger = logging.getLogger(__name__)

# (frame_idx, frame_bgr) -> per-face results; pipeline.py provides the real one
ProcessFn = Callable[[int, np.ndarray], list]

FRAME_WIDTH = 640  # 640x480 keeps detection fast (docs/members/TV4_LEADER_INTEGRATION.md 4.7)
FRAME_HEIGHT = 480


@dataclass(frozen=True)
class RegistrationSettings:
    """Quality gates and timing for the registration capture (config.yaml `app:`)."""

    samples: int = 8  # app.registration_samples
    min_det_score: float = 0.8  # app.registration_min_det_score
    min_sharpness: float = 80.0  # app.registration_min_sharpness (variance of the Laplacian)
    capture_seconds: float = 3.0  # app.registration_capture_seconds: samples are spread over this time
    timeout_seconds: float = 20.0  # app.registration_timeout_seconds: give up if not enough good samples

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "RegistrationSettings":
        app = cfg["app"]
        return cls(
            samples=int(app["registration_samples"]),
            min_det_score=float(app["registration_min_det_score"]),
            min_sharpness=float(app["registration_min_sharpness"]),
            capture_seconds=float(app["registration_capture_seconds"]),
            timeout_seconds=float(app["registration_timeout_seconds"]),
        )


def laplacian_variance(face_rgb: np.ndarray) -> float:
    """Sharpness of a face crop: variance of the Laplacian of its grey image (low = blurry)."""
    gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def check_registration_sample(face: FaceResult, min_det_score: float, min_sharpness: float) -> str | None:
    """Return None if `face` is a usable registration sample, otherwise a short hint for the user.

    A sample is kept only if all three hold: liveness REAL, detector score >= min_det_score,
    sharpness (Laplacian variance) > min_sharpness. Liveness is checked first so a photo or
    screen never counts, however sharp it is.
    """
    if not face.liveness.is_real:
        return "Liveness check failed (SPOOF)"
    if face.det_score < min_det_score:
        return "Face the camera directly"
    if face.face is None or face.embedding is None:
        return "Face not recognisable"
    if laplacian_variance(face.face) <= min_sharpness:
        return "Too blurry - hold still"
    return None


class RegistrationCapture:
    """Collects registration embeddings from successive frames. Pure Python, no Qt.

    Only the largest face is considered (the person registering stands closest). Accepted
    samples are at least capture_seconds / samples apart, so they cover small head turns
    instead of being 8 copies of the same frame.
    """

    def __init__(self, settings: RegistrationSettings, clock: Callable[[], float] = time.monotonic):
        self.settings = settings
        self.clock = clock
        self.embeddings: list[np.ndarray] = []
        self.started = clock()
        self._last_accept: float | None = None
        self._min_gap = settings.capture_seconds / max(settings.samples, 1)

    @property
    def done(self) -> bool:
        return len(self.embeddings) >= self.settings.samples

    @property
    def timed_out(self) -> bool:
        return not self.done and self.clock() - self.started > self.settings.timeout_seconds

    def offer(self, results: list[FaceResult]) -> str:
        """Consider one frame's results; return a hint describing what happened."""
        if self.done:
            return "Done"
        if not results:
            return "No face - look at the camera"
        face = max(results, key=lambda r: r.box[2] * r.box[3])
        problem = check_registration_sample(face, self.settings.min_det_score, self.settings.min_sharpness)
        if problem is not None:
            return problem
        now = self.clock()
        if self._last_accept is not None and now - self._last_accept < self._min_gap:
            return "Turn your head slightly left/right"
        self.embeddings.append(face.embedding)
        self._last_accept = now
        return "Turn your head slightly left/right"


def bgr_to_qimage(frame_bgr: np.ndarray) -> QImage:
    """Convert an OpenCV BGR frame into a QImage that owns its pixel data."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    # copy() detaches the image from the numpy buffer, which is freed once this function returns
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class VideoThread(QThread):
    """Reads the camera in a loop and emits each frame with its processing results.

    QImage (not QPixmap) is emitted because QPixmap must only be created in the GUI thread.
    """

    frame_ready = pyqtSignal(QImage, list, float)  # frame, results, fps
    error = pyqtSignal(str)
    registration_progress = pyqtSignal(int, int, str)  # accepted, needed, hint
    registration_done = pyqtSignal(list)  # list of embeddings, one per accepted sample
    registration_failed = pyqtSignal(str)

    def __init__(self, camera_index: int = 0, process_frame: ProcessFn | None = None, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index
        self.process_frame = process_frame
        self._running = False
        # Set from the GUI thread, read once per frame in run(); a plain attribute swap is atomic
        self._capture: RegistrationCapture | None = None

    def start_registration(self, settings: RegistrationSettings) -> None:
        """Begin collecting registration samples from the next frames (called from the GUI thread)."""
        self._capture = RegistrationCapture(settings)

    def cancel_registration(self) -> None:
        self._capture = None

    @property
    def registering(self) -> bool:
        return self._capture is not None

    def _feed_registration(self, results: list) -> None:
        capture = self._capture
        if capture is None:
            return
        hint = capture.offer(results)
        if capture.done:
            self._capture = None
            self.registration_done.emit(list(capture.embeddings))
        elif capture.timed_out:
            self._capture = None
            self.registration_failed.emit(
                f"Only {len(capture.embeddings)}/{capture.settings.samples} good photos in "
                f"{capture.settings.timeout_seconds:.0f} s. Improve the lighting, hold still and try again."
            )
        else:
            self.registration_progress.emit(len(capture.embeddings), capture.settings.samples, hint)

    def run(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error.emit(
                f"Cannot open camera {self.camera_index}. Close other apps using the camera "
                "or start with --camera 1."
            )
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        self._running = True
        frame_idx = 0
        fps = 0.0
        prev = time.perf_counter()
        try:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    self.error.emit("Camera stopped sending frames.")
                    break
                frame = cv2.flip(frame, 1)  # mirror view feels natural to the person in front of the camera
                results = self.process_frame(frame_idx, frame) if self.process_frame else []
                self._feed_registration(results)

                now = time.perf_counter()
                # Exponential moving average so the FPS counter does not flicker
                fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
                prev = now

                self.frame_ready.emit(bgr_to_qimage(frame), results, fps)
                frame_idx += 1
        except Exception:
            logger.exception("Video thread crashed")
            self.error.emit("Processing error, see the terminal log for details.")
        finally:
            cap.release()

    def stop(self) -> None:
        """Ask the loop to finish and block until the camera is released."""
        self._running = False
        self.wait()
