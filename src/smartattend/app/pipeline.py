"""Per-frame processing pipeline (Member 4): detection -> liveness -> recognition -> emotion.

No Qt here, so it is unit-testable without a window or camera. VideoThread calls
`pipeline(frame_idx, frame_bgr)` and emits the results to the GUI. Order and SPOOF early stop:
docs/members/TV4_LEADER_INTEGRATION.md section 4.1. Each face gets a track_id from the IoU
tracker; the emotion cache and the attendance decision (section 4.5) are kept per track.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

import numpy as np

from smartattend.common.config import resolve
from smartattend.common.interfaces import (
    EmotionClassifier,
    EmotionResult,
    FaceDetector,
    FaceEmbedder,
    LivenessChecker,
    LivenessResult,
)

from .attendance import AttendanceDecider
from .attendance_db import AttendanceDB
from .gallery import InMemoryGallery
from .registration import laplacian_variance
from .tracker import IoUTracker

logger = logging.getLogger(__name__)

UNKNOWN = "Unknown"
UNCLEAR = "Face unclear"  # shown instead of a guess when the crop is too blurry or uncertain


@dataclass
class FaceResult:
    """Everything the GUI needs to draw one face."""

    box: tuple[int, int, int, int]  # x, y, w, h in frame pixels
    det_score: float
    liveness: LivenessResult
    name: str | None = None  # None for SPOOF faces: recognition is skipped
    employee_id: str | None = None  # None when the face matches nobody
    match_score: float | None = None
    emotion: EmotionResult | None = None
    # Aligned RGB crop and its embedding, reused by the registration capture (embedding is None for SPOOF)
    face: np.ndarray | None = field(default=None, repr=False, compare=False)
    embedding: np.ndarray | None = field(default=None, repr=False, compare=False)
    track_id: int | None = None  # same person across frames (IoU tracker)
    checked_in_at: datetime | None = None  # this employee's check-in, while inside the cooldown
    new_checkin: bool = False  # True only on the frame a check-in was logged for this track
    unclear: bool = False  # crop failed the recognition quality gate: not identified on this frame

    @property
    def status(self) -> str:
        """'spoof' (red box), 'known' (green) or 'unknown' (yellow)."""
        if not self.liveness.is_real:
            return "spoof"
        return "known" if self.employee_id is not None else "unknown"


class Pipeline:
    """Callable with the VideoThread ProcessFn signature: (frame_idx, frame_bgr) -> list[FaceResult]."""

    def __init__(
        self,
        detector: FaceDetector,
        liveness: LivenessChecker,
        embedder: FaceEmbedder,
        emotion: EmotionClassifier,
        gallery: InMemoryGallery,
        emotion_every_n: int = 3,
        tracker: IoUTracker | None = None,
        attendance: AttendanceDecider | None = None,
        attendance_db: AttendanceDB | None = None,
        clock: Callable[[], datetime] = datetime.now,
        min_det_score: float = 0.0,
        min_sharpness: float = 0.0,
    ):
        self.detector = detector
        self.liveness = liveness
        self.embedder = embedder
        self.emotion = emotion
        self.gallery = gallery
        self.emotion_every_n = max(1, emotion_every_n)
        self.tracker = tracker or IoUTracker()
        self.attendance = attendance  # None: no attendance decisions (e.g. pure pipeline tests)
        self.attendance_db = attendance_db
        self.clock = clock
        # Recognition quality gate: below either value the face is "unclear", never guessed
        self.min_det_score = min_det_score
        self.min_sharpness = min_sharpness
        self._emotion_cache: dict[int, EmotionResult] = {}  # last emotion per track, reused on skipped frames
        self.warnings: list[str] = []  # model-loading problems shown in the GUI (set by build_pipeline)
        self.timings: dict[str, float] = {}  # ms per stage on the last frame, for FPS tuning (section 4.7)

    def __call__(self, frame_idx: int, frame_bgr: np.ndarray) -> list[FaceResult]:
        timings = dict.fromkeys(("detection", "liveness", "recognition", "emotion"), 0.0)

        t = time.perf_counter()
        faces = self.detector.detect(frame_bgr)
        timings["detection"] = _ms_since(t)

        track_ids = self.tracker.update([det.box for det in faces])
        for track_id in self.tracker.removed:  # faces that left: a newcomer must not inherit their state
            self._emotion_cache.pop(track_id, None)
            if self.attendance is not None:
                self.attendance.forget(track_id)

        now = self.clock()
        run_emotion = frame_idx % self.emotion_every_n == 0
        results: list[FaceResult] = []
        for track_id, det in zip(track_ids, faces):
            t = time.perf_counter()
            live = self.liveness.check(det.face)
            timings["liveness"] += _ms_since(t)
            if not live.is_real:
                # SPOOF stops here: never recognised, never logged; it also resets the REAL streak
                self._emotion_cache.pop(track_id, None)
                if self.attendance is not None:
                    self.attendance.update(track_id, False, None, now)
                results.append(FaceResult(det.box, det.score, live, face=det.face, track_id=track_id))
                continue

            t = time.perf_counter()
            embedding = self.embedder.embed(det.face)  # always computed: registration reuses it
            unclear = det.score < self.min_det_score or (
                self.min_sharpness > 0 and laplacian_variance(det.face) <= self.min_sharpness
            )
            employee_id, name, match_score = (None, None, None) if unclear else self.gallery.identify(embedding)
            timings["recognition"] += _ms_since(t)

            t = time.perf_counter()
            if run_emotion or track_id not in self._emotion_cache:
                self._emotion_cache[track_id] = self.emotion.predict(det.face)
            timings["emotion"] += _ms_since(t)

            result = FaceResult(
                box=det.box,
                det_score=det.score,
                liveness=live,
                name=name or (UNCLEAR if unclear else UNKNOWN),
                employee_id=employee_id,
                match_score=match_score,
                emotion=self._emotion_cache[track_id],
                face=det.face,
                embedding=embedding,
                track_id=track_id,
                unclear=unclear,
            )
            if self.attendance is not None:
                self._decide_attendance(result, now)
            results.append(result)

        self.timings = timings
        return results

    def _decide_attendance(self, result: FaceResult, now: datetime) -> None:
        frame_id = result.employee_id  # this frame's own match, before smoothing
        logged = self.attendance.update(result.track_id, True, frame_id, now)
        if logged is not None:
            if self.attendance_db is not None:
                # The vote winner can differ from this frame's match: only keep the score if it is theirs
                self.attendance_db.log_attendance(
                    logged,
                    match_score=result.match_score if logged == frame_id else None,
                    liveness_score=result.liveness.score,
                    emotion=result.emotion.label,
                    timestamp=now,
                )
            logger.info("Check-in: %s at %s", logged, now.strftime("%H:%M:%S"))
            result.new_checkin = True

        # Show the track's vote winner (same rule as the check-in), not this frame's match:
        # the label stops flickering and one lucky frame of a stranger no longer turns green
        winner = self.attendance.voted_identity(result.track_id)
        if winner != frame_id:
            result.employee_id = winner
            if winner is None:
                result.name = UNCLEAR if result.unclear else UNKNOWN
            else:
                result.name = self.gallery.name_of(winner)
                result.match_score = self.gallery.score_of(winner, result.embedding)
        result.checked_in_at = self.attendance.checked_in_at(result.employee_id, now)

    def close(self) -> None:
        if hasattr(self.detector, "close"):
            self.detector.close()
        if self.attendance_db is not None:
            self.attendance_db.close()


def build_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Build the pipeline from config.yaml: real detector + real or dummy models (models_loader)."""
    # Imported here so the pipeline module (and its tests) need neither mediapipe nor torch
    from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector

    from .models_loader import load_models

    rec, app = cfg["recognition"], cfg["app"]
    models = load_models(cfg)
    attendance_db = AttendanceDB(resolve(cfg["paths"]["database"]))
    pipeline = Pipeline(
        detector=MediaPipeFaceDetector.from_config(cfg),
        liveness=models.liveness,
        embedder=models.embedder,
        emotion=models.emotion,
        gallery=InMemoryGallery(rec["metric"], rec["threshold"], rec["top_k"], rec["min_margin"]),
        emotion_every_n=cfg["emotion"]["every_n_frames"],
        tracker=IoUTracker(app["tracker_iou_threshold"], app["tracker_max_missed"]),
        attendance=AttendanceDecider.from_config(cfg, last_checkin=attendance_db.last_checkin),
        attendance_db=attendance_db,
        min_det_score=float(rec["min_det_score"]),
        min_sharpness=float(rec["min_sharpness"]),
    )
    pipeline.warnings = models.warnings
    return pipeline


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0
