"""Registration capture and the unknown-person banner timer (issue #47, TV4 plan section 4.4). No Qt.

While a RegistrationCapture is active, VideoThread offers it every processed frame; good samples
(liveness REAL, detector score, sharpness) are collected until `samples` embeddings are in hand.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import cv2
import numpy as np

if TYPE_CHECKING:
    from .pipeline import FaceResult

TURN_HEAD = "Turn your head slightly left/right"


def laplacian_variance(face_rgb: np.ndarray) -> float:
    """Sharpness of a face crop: variance of the Laplacian of its grey image (low = blurry)."""
    return float(cv2.Laplacian(cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


@dataclass(frozen=True)
class RegistrationSettings:
    """Quality gates and timing for the registration capture (config.yaml `app.registration_*`)."""

    samples: int = 8
    min_det_score: float = 0.8
    min_sharpness: float = 80.0  # variance of the Laplacian
    capture_seconds: float = 3.0  # accepted samples are spread over this time
    timeout_seconds: float = 20.0  # give up if not enough good samples arrive

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> RegistrationSettings:
        app = cfg["app"]
        return cls(
            samples=int(app["registration_samples"]),
            min_det_score=float(app["registration_min_det_score"]),
            min_sharpness=float(app["registration_min_sharpness"]),
            capture_seconds=float(app["registration_capture_seconds"]),
            timeout_seconds=float(app["registration_timeout_seconds"]),
        )


def check_registration_sample(face: FaceResult, min_det_score: float, min_sharpness: float) -> str | None:
    """None if `face` is a usable sample, else a short hint. Liveness first: a photo never counts, however sharp."""
    if not face.liveness.is_real:
        return "Liveness check failed (SPOOF)"
    if face.det_score < min_det_score:
        return "Face the camera directly"
    if laplacian_variance(face.face) <= min_sharpness:
        return "Too blurry - hold still"
    return None


class RegistrationCapture:
    """Collects embeddings of the largest face (the person registering stands closest).

    Accepted samples are at least capture_seconds / samples apart, so they cover small
    head turns instead of being 8 copies of the same frame.
    """

    def __init__(self, settings: RegistrationSettings, clock: Callable[[], float] = time.monotonic):
        self.settings = settings
        self.clock = clock
        self.embeddings: list[np.ndarray] = []
        self.started = clock()
        self._last_accept = -float("inf")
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
        if now - self._last_accept >= self._min_gap:
            self.embeddings.append(face.embedding)
            self._last_accept = now
        return TURN_HEAD


class DwellTimer:
    """True once a condition has held for `hold_s` seconds; gaps shorter than `grace_s` (detector flicker) are ignored."""

    def __init__(self, hold_s: float, grace_s: float = 0.5):
        self.hold_s = hold_s
        self.grace_s = grace_s
        self._since: float | None = None
        self._last_active = 0.0

    def update(self, active: bool, now: float) -> bool:
        if active:
            if self._since is None:
                self._since = now
            self._last_active = now
        elif self._since is not None and now - self._last_active > self.grace_s:
            self._since = None
        return self._since is not None and now - self._since >= self.hold_s

    def reset(self) -> None:
        self._since = None
