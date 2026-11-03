"""Webcam capture thread: reads frames, runs the processing step, emits results to the GUI.

All camera I/O and model inference happen here, never in the GUI thread, so the window
stays responsive even when a model is slow. While a RegistrationCapture is active, every
processed frame is also offered to it (registration.py).
"""

from __future__ import annotations

import logging
import time
from typing import Callable

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from .registration import RegistrationCapture, RegistrationSettings

logger = logging.getLogger(__name__)

# (frame_idx, frame_bgr) -> per-face results; pipeline.py provides the real one
ProcessFn = Callable[[int, np.ndarray], list]

FRAME_WIDTH = 640  # 640x480 keeps detection fast (docs/members/TV4_LEADER_INTEGRATION.md 4.7)
FRAME_HEIGHT = 480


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

    def _feed_registration(self, results: list) -> None:
        capture = self._capture
        if capture is None:
            return
        hint = capture.offer(results)
        needed = capture.settings.samples
        if capture.done:
            self._capture = None
            self.registration_done.emit(list(capture.embeddings))
        elif capture.timed_out:
            self._capture = None
            self.registration_failed.emit(
                f"Only {len(capture.embeddings)}/{needed} good photos in {capture.settings.timeout_seconds:.0f} s. "
                "Improve the lighting, hold still and try again."
            )
        else:
            self.registration_progress.emit(len(capture.embeddings), needed, hint)

    def run(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error.emit(f"Cannot open camera {self.camera_index}. Close other apps using the camera "
                            "or start with --camera 1.")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        self._running = True
        frame_idx, fps, prev = 0, 0.0, time.perf_counter()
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
                fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)  # moving average so the counter does not flicker
                prev = now
                self.frame_ready.emit(bgr_to_qimage(frame), results, fps)
                frame_idx += 1
        except Exception:  # a model error must not kill the thread silently
            logger.exception("Video thread crashed")
            self.error.emit("Processing error, see the terminal log for details.")
        finally:
            cap.release()

    def stop(self) -> None:
        """Ask the loop to finish and block until the camera is released."""
        self._running = False
        self.wait()
