"""Per-frame processing pipeline (Member 4): detection -> liveness -> recognition -> emotion.

No Qt import here, so the pipeline is unit-testable without a window or a camera.
VideoThread calls `pipeline(frame_idx, frame_bgr)` and emits the returned list to the GUI.
Order and SPOOF early stop: docs/members/TV4_LEADER_INTEGRATION.md section 4.1.
Each face gets a track_id from the IoU tracker; the emotion cache and the attendance
decision (section 4.5) are kept per track, then check-ins go to AttendanceDB.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

import cv2
import numpy as np

from smartattend.common.interfaces import (
    EmotionClassifier,
    EmotionResult,
    FaceDetector,
    FaceEmbedder,
    LivenessChecker,
    LivenessResult,
)
from smartattend.common.config import resolve
from smartattend.common.metrics import l2_normalize, similarity_score

from .attendance import AttendanceDecider
from .attendance_db import AttendanceDB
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
    # Aligned RGB crop and its embedding, kept so the registration capture can reuse them
    # without running the models again. `embedding` is None for SPOOF faces (recognition is skipped).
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


class InMemoryGallery:
    """Stand-in for Hung's FaceDatabase (issue #20): same enroll/identify/find_duplicate idea, no SQLite.

    Every registration sample is kept (no averaging): a person's score is the mean of their
    `top_k` best sample scores, so one frontal sample is not blurred by the head-turn samples.
    A match also needs a `min_margin` lead over the second-best PERSON, which stops one face
    from flipping between two similar-looking employees.

    Replace with FaceDatabase once it lands. The app calls identify() (video thread) and
    find_duplicate() / enroll() / `in` (GUI thread), so every method takes the same lock.
    """

    def __init__(self, metric: str = "cosine", threshold: float = 0.45, top_k: int = 1, min_margin: float = 0.0):
        self.metric = metric
        # similarity_score is "higher = more similar" for both metrics (euclidean -> -distance),
        # so a distance threshold from the ROC curve is negated to compare the same way
        self.min_score = threshold if metric == "cosine" else -threshold
        self.top_k = max(1, int(top_k))
        self.min_margin = float(min_margin)
        self._ids: list[str] = []
        self._names: list[str] = []
        self._samples: list[np.ndarray] = []  # one (n_samples, dim) matrix per person
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, employee_id: object) -> bool:
        with self._lock:
            return employee_id in self._ids

    def name_of(self, employee_id: str) -> str | None:
        with self._lock:
            return self._names[self._ids.index(employee_id)] if employee_id in self._ids else None

    def enroll(self, employee_id: str, name: str, embeddings: list[np.ndarray]) -> None:
        """Store every registration embedding (L2-normalised) for this person."""
        if not embeddings:
            raise ValueError("enroll() needs at least one embedding")
        samples = l2_normalize(np.stack(embeddings)).astype(np.float32)
        with self._lock:
            if employee_id in self._ids:
                raise ValueError(f"Employee ID {employee_id!r} is already registered")
            self._ids.append(employee_id)
            self._names.append(name)
            self._samples.append(samples)

    def _person_scores(self, embedding: np.ndarray) -> np.ndarray:
        """Score of every person (caller holds the lock): mean of their top_k sample scores."""
        query = embedding[None, :]
        scores = []
        for samples in self._samples:
            per_sample = np.sort(similarity_score(samples, query, self.metric))[::-1]
            scores.append(float(np.mean(per_sample[: self.top_k])))
        return np.asarray(scores)

    def score_of(self, employee_id: str, embedding: np.ndarray) -> float | None:
        """This frame's score against one person, e.g. the vote winner shown in the GUI."""
        with self._lock:
            if employee_id not in self._ids:
                return None
            return float(self._person_scores(embedding)[self._ids.index(employee_id)])

    def identify(self, embedding: np.ndarray) -> tuple[str | None, str | None, float | None]:
        """Return (employee_id, name, score) of the best match, or (None, None, score) if rejected.

        Rejected when the best score is below the threshold, or when the second-best person
        is closer than `min_margin` (ambiguous between two people).
        """
        with self._lock:
            if not self._samples:
                return None, None, None
            scores = self._person_scores(embedding)
            order = np.argsort(scores)[::-1]
            best = int(order[0])
            score = float(scores[best])
            if score < self.min_score:
                return None, None, score
            if len(order) > 1 and score - float(scores[order[1]]) < self.min_margin:
                return None, None, score
            return self._ids[best], self._names[best], score

    def find_duplicate(self, embeddings: list[np.ndarray]) -> str | None:
        """Return the ID of an already registered person who matches these samples, if any.

        The new samples' mean is matched with identify(), so "duplicate" means
        "the app would already recognise this person as X".
        """
        if not embeddings:
            return None
        return self.identify(_template(embeddings))[0]


def _template(embeddings: list[np.ndarray]) -> np.ndarray:
    """Re-normalised mean of the samples (used only for the duplicate check)."""
    return l2_normalize(np.mean(np.stack(embeddings), axis=0)).astype(np.float32)


def laplacian_variance(face_rgb: np.ndarray) -> float:
    """Sharpness of a face crop: variance of the Laplacian of its grey image (low = blurry)."""
    gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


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
        # Last emotion per track, reused on frames where emotion is skipped
        self._emotion_cache: dict[int, EmotionResult] = {}
        # Problems found while loading models, shown in the GUI (filled by build_pipeline)
        self.warnings: list[str] = []
        # Milliseconds spent in each stage on the last frame, for FPS tuning (TV4 plan section 4.7)
        self.timings: dict[str, float] = {}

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
            # The embedding is always computed (registration reuses it); only matching is gated
            embedding = self.embedder.embed(det.face)
            unclear = det.score < self.min_det_score or (
                self.min_sharpness > 0 and laplacian_variance(det.face) <= self.min_sharpness
            )
            if unclear:
                employee_id, name, match_score = None, None, None
            else:
                employee_id, name, match_score = self.gallery.identify(embedding)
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
            self._decide_attendance(result, now)
            results.append(result)

        self.timings = timings
        return results

    def _decide_attendance(self, result: FaceResult, now: datetime) -> None:
        if self.attendance is None:
            return
        frame_id = result.employee_id  # this frame's own match, before smoothing
        logged = self.attendance.update(result.track_id, True, frame_id, now)
        if logged is not None:
            if self.attendance_db is not None:
                # The vote winner can differ from this frame's match: only keep the score if it is theirs
                self.attendance_db.log_attendance(
                    logged,
                    match_score=result.match_score if logged == frame_id else None,
                    liveness_score=result.liveness.score,
                    emotion=result.emotion.label if result.emotion is not None else None,
                    timestamp=now,
                )
            logger.info("Check-in: %s at %s", logged, now.strftime("%H:%M:%S"))
            result.new_checkin = True
        self._smooth_identity(result)
        result.checked_in_at = self.attendance.checked_in_at(result.employee_id, now)

    def _smooth_identity(self, result: FaceResult) -> None:
        """Show the track's vote winner (same rule as the check-in), not this frame's match.

        The label then stops flickering between people, and a single lucky frame of a
        stranger no longer turns their box green.
        """
        winner = self.attendance.voted_identity(result.track_id)
        if winner == result.employee_id:
            return
        result.employee_id = winner
        if winner is None:
            result.name = UNCLEAR if result.unclear else UNKNOWN
            return
        result.name = self.gallery.name_of(winner) or winner
        if result.embedding is not None:
            result.match_score = self.gallery.score_of(winner, result.embedding)

    def close(self) -> None:
        close = getattr(self.detector, "close", None)
        if close is not None:
            close()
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
        gallery=InMemoryGallery(
            rec["metric"], rec["threshold"], top_k=rec.get("top_k", 1), min_margin=rec.get("min_margin", 0.0)
        ),
        emotion_every_n=cfg["emotion"]["every_n_frames"],
        tracker=IoUTracker(app["tracker_iou_threshold"], app["tracker_max_missed"]),
        attendance=AttendanceDecider.from_config(cfg, last_checkin=attendance_db.last_checkin),
        attendance_db=attendance_db,
        min_det_score=float(rec.get("min_det_score", 0.0)),
        min_sharpness=float(rec.get("min_sharpness", 0.0)),
    )
    pipeline.warnings = models.warnings
    return pipeline


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0
