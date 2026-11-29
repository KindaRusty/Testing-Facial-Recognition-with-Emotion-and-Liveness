"""Webcam capture thread: reads frames, runs the processing step, emits results to the GUI.

All camera I/O and model inference happen here, never in the GUI thread, so the window
stays responsive even when a model is slow. While a RegistrationCapture is active, every
processed frame is also offered to it (registration.py).
"""

from __future__ import annotations

import logging
import time
from threading import Lock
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
# A webcam can drop a frame now and then: retry this many reads (~30 ms apart) before reopening the
# camera once, and give up only after the same number of failures again.
MAX_READ_FAILURES = 30
# One failed frame (a model or database error) must not stop the video: skip that frame's results
# and stop only when this many frames in a row fail.
MAX_PROCESS_ERRORS = 30
READ_RETRY_MS = 30
# Closing the window waits this long for the loop to end; a camera driver that is stuck inside
# open/read is then released from outside, and as a last resort the thread is terminated, so the
# window always closes instead of freezing.
STOP_WAIT_MS = 3000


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
    status = pyqtSignal(str)  # e.g. "Opening camera 0 ..." while nothing is shown yet
    registration_progress = pyqtSignal(object, int, int, str)  # capture, accepted, needed, hint
    registration_done = pyqtSignal(object)  # completed RegistrationCapture
    registration_failed = pyqtSignal(object, str)  # capture, message

    def __init__(self, camera_index: int = 0, process_frame: ProcessFn | None = None, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index
        self.process_frame = process_frame
        # Set once by stop() and never cleared: a stop that arrives while the camera is still opening
        # must end the thread too (a plain "running" flag set after opening would overwrite it)
        self._stop_requested = False
        self._cap = None  # current cv2.VideoCapture, so stop() can release a camera stuck in read()
        self._capture_lock = Lock()
        self._capture: RegistrationCapture | None = None

    def start_registration(self, settings: RegistrationSettings) -> RegistrationCapture:
        """Begin collecting registration samples from the next frames (called from the GUI thread)."""
        capture = RegistrationCapture(settings)
        with self._capture_lock:
            self._capture = capture
        return capture

    def cancel_registration(self) -> None:
        with self._capture_lock:
            self._capture = None

    def _feed_registration(self, results: list) -> None:
        capture = self._capture
        if capture is None:
            return
        hint = capture.offer(results)
        needed = capture.settings.samples
        done, timed_out = capture.done, capture.timed_out
        with self._capture_lock:
            if self._capture is not capture:
                return
            if done or timed_out:
                self._capture = None
        if done:
            self.registration_done.emit(capture)
        elif timed_out:
            self.registration_failed.emit(
                capture,
                f"Only {len(capture.samples)}/{needed} good photos in {capture.settings.timeout_seconds:.0f} s. "
                "Improve the lighting, hold still and try again."
            )
        else:
            self.registration_progress.emit(capture, len(capture.samples), needed, hint)

    def _open_camera(self):
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        return cap

    def _process(self, frame_idx: int, frame: np.ndarray) -> list:
        results = self.process_frame(frame_idx, frame) if self.process_frame else []
        self._feed_registration(results)
        return results

    def run(self) -> None:
        self.status.emit(f"Opening camera {self.camera_index} ...")
        cap = self._cap = self._open_camera()
        if self._stop_requested:  # the window was closed while the camera was opening
            if cap is not None:
                cap.release()
            return
        if cap is None:
            self.error.emit(f"Cannot open camera {self.camera_index}. Close other apps using the camera "
                            "or start with --camera 1.")
            return

        frame_idx, fps, prev = 0, 0.0, time.perf_counter()
        read_failures = process_errors = 0
        reopened = False
        try:
            while not self._stop_requested:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    read_failures += 1
                    if read_failures < MAX_READ_FAILURES:
                        self.msleep(READ_RETRY_MS)
                        continue
                    if reopened:
                        self.error.emit("Camera stopped sending frames.")
                        break
                    logger.warning("No frame from camera %s for %d reads: reopening it", self.camera_index,
                                   read_failures)
                    cap.release()
                    cap = self._cap = self._open_camera()
                    reopened, read_failures = True, 0
                    if cap is None:
                        self.error.emit("Camera stopped sending frames.")
                        return
                    continue
                read_failures, reopened = 0, False
                frame = cv2.flip(frame, 1)  # mirror view feels natural to the person in front of the camera
                try:
                    results = self._process(frame_idx, frame)
                    process_errors = 0
                except Exception:  # noqa: BLE001 - one bad frame must not stop the video
                    process_errors += 1
                    logger.exception("Processing failed on frame %d (%d in a row)", frame_idx, process_errors)
                    if process_errors >= MAX_PROCESS_ERRORS:
                        self.error.emit("Processing error on every frame, see the terminal log for details.")
                        break
                    results = []  # show the plain frame and carry on

                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)  # moving average so the counter does not flicker
                prev = now
                self.frame_ready.emit(bgr_to_qimage(frame), results, fps)
                frame_idx += 1
        except Exception:  # anything outside the per-frame guard (e.g. drawing the QImage)
            logger.exception("Video thread crashed")
            self.error.emit("Processing error, see the terminal log for details.")
        finally:
            if cap is not None:
                cap.release()

    def stop(self, wait_ms: int = STOP_WAIT_MS) -> None:
        """Ask the loop to finish and wait for it, but never block the window forever.

        A webcam driver can hang inside open() or read() (camera busy in another app, USB hiccup).
        Then the camera is released from here, which unblocks most drivers, and if the thread is
        still stuck it is terminated: the app is closing, so losing that thread is harmless.
        """
        self._stop_requested = True
        if self.wait(wait_ms):
            return
        logger.warning("Video thread did not stop within %d ms: releasing the camera", wait_ms)
        cap = self._cap
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001 - best effort while closing
                logger.exception("Releasing the camera failed")
        if not self.wait(wait_ms):
            logger.error("Video thread still blocked in the camera driver: terminating it")
            self.terminate()
            self.wait(1000)
