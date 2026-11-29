"""Per-frame processing pipeline (Member 4): detection -> liveness -> recognition -> emotion.

No Qt here, so it is unit-testable without a window or camera. VideoThread calls
`pipeline(frame_idx, frame_bgr)` and emits the results to the GUI. Order and SPOOF early stop:
docs/members/TV4_LEADER_INTEGRATION.md section 4.1. Each face gets a track_id from the IoU
tracker; the emotion cache and the attendance decision (section 4.5) are kept per track.
Identified employees' emotions go to the emotion_log table, at most once per `emotion_log_seconds`.
"""

from __future__ import annotations

import csv
from collections import deque
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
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
from smartattend.emotion.inference import apply_neutral_gate, ema_smooth

from .alerts import SecurityAlert, SecurityMonitor, SecuritySettings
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
    closest: tuple[str, float] | None = None  # (name, score) of the nearest registered person, even if rejected
    threshold: float | None = None  # gallery.min_score on this frame (same scale as the scores), shown next to them
    visitor_key: int | None = None  # stranger's visitor number once the security monitor has clustered it (#53)
    alert: SecurityAlert | None = None  # set only on the frame a security alert was raised for this face (#53)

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
        debug_csv: str | Path | None = None,
        emotion_log_seconds: float = 10.0,
        liveness_smooth_window: int = 1,
        adaptive_template: bool = False,
        emotion_ema_alpha: float = 0.50,
        emotion_neutral_gate: float = 0.12,
        security: SecurityMonitor | None = None,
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
        self._emotion_cache: dict[int, EmotionResult] = {}  # last emotion per track, reused on skipped frames; .probs holds smoothed distribution
        self.emotion_ema_alpha = float(emotion_ema_alpha)
        self.emotion_neutral_gate = float(emotion_neutral_gate)
        self.warnings: list[str] = []  # model-loading problems shown in the GUI (set by build_pipeline)
        self.timings: dict[str, float] = {}  # ms per stage on the last frame, for FPS tuning (section 4.7)
        self._csv = _ScoreLog(debug_csv) if debug_csv else None  # per-face scores for threshold tuning (#22)
        # emotion_log throttle (TV3 plan section 4): one row per employee per N seconds; 0 = off
        self.emotion_log_seconds = float(emotion_log_seconds)
        self._emotion_logged_at: dict[str, datetime] = {}
        # liveness.smooth_window: P(real) averaged over the last N frames of the same track (TV2 plan 3.6);
        # kept here, per track, because one checker sees every face in the frame. 1 = off
        self.liveness_smooth_window = max(1, int(liveness_smooth_window))
        self._live_scores: dict[int, deque[float]] = {}
        # #16 B: recognition.adaptive_template - identified REAL faces refine that person's template
        self.adaptive_template = bool(adaptive_template)
        # #53: unknown-visitor and spoof-attempt alerts (app/alerts.py); None = off
        self.security = security
        self.last_alerts: list[SecurityAlert] = []
        self.gallery_store = None  # app/gallery_store.py: saves registrations across restarts (set by build_pipeline)

    def _smoothed_liveness(self, track_id: int, live: LivenessResult) -> LivenessResult:
        if self.liveness_smooth_window <= 1:
            return live
        scores = self._live_scores.setdefault(track_id, deque(maxlen=self.liveness_smooth_window))
        scores.append(float(live.score))
        mean = sum(scores) / len(scores)
        threshold = float(getattr(self.liveness, "threshold", 0.5))
        return LivenessResult(is_real=mean >= threshold, score=mean)

    def __call__(self, frame_idx: int, frame_bgr: np.ndarray) -> list[FaceResult]:
        timings = dict.fromkeys(("detection", "liveness", "recognition", "emotion"), 0.0)

        t = time.perf_counter()
        faces = self.detector.detect(frame_bgr)
        timings["detection"] = _ms_since(t)

        track_ids = self.tracker.update([det.box for det in faces])
        for track_id in self.tracker.removed:  # faces that left: a newcomer must not inherit their state
            self._forget_track_state(track_id)
            if self.attendance is not None:
                self.attendance.forget(track_id)

        now = self.clock()
        run_emotion = frame_idx % self.emotion_every_n == 0
        results: list[FaceResult] = []
        for track_id, det in zip(track_ids, faces):
            t = time.perf_counter()
            live = self._smoothed_liveness(track_id, self.liveness.check(det.face))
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
            sharpness = laplacian_variance(det.face) if self.min_sharpness > 0 or self._csv else None
            unclear = det.score < self.min_det_score or (self.min_sharpness > 0 and sharpness <= self.min_sharpness)
            ranked = self.gallery.rank(embedding)
            employee_id, name, match_score = (None, None, None) if unclear else self.gallery.decide(ranked)
            timings["recognition"] += _ms_since(t)

            t = time.perf_counter()
            if run_emotion or track_id not in self._emotion_cache:
                raw_emo = self.emotion.predict(det.face)
                prev_probs = self._emotion_cache[track_id].probs if track_id in self._emotion_cache else None
                smoothed_probs = ema_smooth(prev_probs, raw_emo.probs, alpha=self.emotion_ema_alpha)
                label = apply_neutral_gate(smoothed_probs, threshold=self.emotion_neutral_gate)
                self._emotion_cache[track_id] = EmotionResult(label=label, probs=smoothed_probs)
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
                closest=(ranked[0][2], ranked[0][0]) if ranked else None,
                threshold=self.gallery.min_score,
            )
            if self.attendance is not None:
                self._decide_attendance(result, now)
            if self.adaptive_template and not unclear and result.employee_id is not None:
                self.gallery.adapt(result.employee_id, embedding)  # #16 B: only REAL faces reach this line
            self._log_emotion(result, now)
            if self._csv is not None:
                self._csv.write(now, result, ranked, sharpness)
            results.append(result)

        if self.security is not None:  # after attendance, so "unknown" is the track's voted label, not one frame
            self.last_alerts = self.security.update(results, frame_bgr, now)
        self.timings = timings
        return results

    def _decide_attendance(self, result: FaceResult, now: datetime) -> None:
        frame_id = result.employee_id  # this frame's own match, before smoothing
        # A newcomer can inherit a track (IoU) from the person who just left or stood behind them:
        # once the face stops matching the track's identity for a few frames, the track starts over.
        # "Stops matching" = below the threshold for the old person, OR clearly identified as somebody
        # else (decide() already applied threshold + min_margin): on the webcam two different people
        # often score above the threshold against each other, so the first test alone kept the old name.
        previous = self.attendance.voted_identity(result.track_id)
        if previous is not None and not result.unclear:
            someone_else = frame_id is not None and frame_id != previous
            mismatched = someone_else or self.gallery.score_of(previous, result.embedding) < self.gallery.min_score
            if self.attendance.note_mismatch(result.track_id, mismatched):
                self._forget_track_state(result.track_id)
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

    def _forget_track_state(self, track_id: int) -> None:
        """A different person took over this track: drop what was smoothed over the previous person.

        Attendance already reset its votes (note_mismatch). Without this the newcomer kept the old
        person's averaged P(real) for up to smooth_window frames (a phone held up right after a REAL
        face stayed REAL for ~5 frames), their emotion EMA, and their stranger/spoof streaks.
        """
        self._live_scores.pop(track_id, None)
        self._emotion_cache.pop(track_id, None)
        if self.security is not None:
            self.security.forget([track_id])

    def _log_emotion(self, result: FaceResult, now: datetime) -> None:
        """Store the emotion of an identified (green-box) employee, at most once per emotion_log_seconds."""
        employee_id = result.employee_id  # already the track's vote winner when attendance is on
        if employee_id is None or self.attendance_db is None or self.emotion_log_seconds <= 0:
            return
        last = self._emotion_logged_at.get(employee_id)
        if last is not None and (now - last).total_seconds() < self.emotion_log_seconds:
            return
        self._emotion_logged_at[employee_id] = now
        emotion = result.emotion
        self.attendance_db.log_emotion(employee_id, emotion.label, float(emotion.probs.max()), timestamp=now)
    _log_continuous_emotion = _log_emotion

    def close(self) -> None:
        if hasattr(self.detector, "close"):
            self.detector.close()
        if self._csv is not None:
            self._csv.close()
        if self.attendance_db is not None:
            self.attendance_db.close()
        if self.gallery_store is not None:
            self.gallery_store.close()


def build_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Build the pipeline from config.yaml: real detector + real or dummy models (models_loader)."""
    # Imported here so the pipeline module (and its tests) need neither mediapipe nor torch
    from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector

    from .models_loader import load_models

    from .gallery_store import GalleryStore, model_tag

    rec, app = cfg["recognition"], cfg["app"]
    models = load_models(cfg)
    tag = model_tag(resolve(rec["weights"]), models.embedder)
    gallery, gallery_warning = build_gallery(rec, tag)
    attendance_db = AttendanceDB(resolve(cfg["paths"]["database"]))
    pipeline = Pipeline(
        detector=MediaPipeFaceDetector.from_config(cfg),
        liveness=models.liveness,
        embedder=models.embedder,
        emotion=models.emotion,
        gallery=gallery,
        emotion_every_n=cfg["emotion"]["every_n_frames"],
        tracker=IoUTracker(app["tracker_iou_threshold"], app["tracker_max_missed"]),
        attendance=AttendanceDecider.from_config(cfg, last_checkin=attendance_db.last_checkin),
        attendance_db=attendance_db,
        min_det_score=float(rec["min_det_score"]),
        min_sharpness=float(rec["min_sharpness"]),
        debug_csv=resolve(app["debug_scores_csv"]) if app["debug_scores_csv"] else None,
        emotion_log_seconds=float(app["emotion_log_seconds"]),
        liveness_smooth_window=int(cfg["liveness"].get("smooth_window", 1)),
        adaptive_template=bool(rec.get("adaptive_template", False)),
        emotion_ema_alpha=float(cfg["emotion"].get("ema_alpha", 0.50)),
        emotion_neutral_gate=float(cfg["emotion"].get("neutral_gate_threshold", 0.12)),
        security=SecurityMonitor(SecuritySettings.from_config(cfg), attendance_db),
    )
    pipeline.warnings = models.warnings + ([gallery_warning] if gallery_warning else [])
    # Registrations survive a restart: reload the people saved with this recognition model
    try:
        store = GalleryStore(resolve(cfg["paths"]["database"]), tag,
                             metric=rec["metric"], threshold=float(rec["threshold"]))
        warning = store.load_into(pipeline.gallery)
        pipeline.gallery_store = store
        if warning:
            pipeline.warnings.append(f"Registration: {warning}")
    except Exception as exc:  # noqa: BLE001 - the app still runs, registrations just are not saved
        logger.exception("Could not open the saved registrations")
        pipeline.warnings.append(f"Registration: saved people could not be loaded ({type(exc).__name__}: {exc}); "
                                 "new registrations last until the app closes")
    return pipeline


def build_gallery(rec: dict[str, Any], tag: str) -> tuple[InMemoryGallery, str | None]:
    """Gallery from config.yaml `recognition:`; with score_norm: asnorm, a cohort-normalised one.

    The cohort file must have been built for this exact recognition model (`tag`, gallery_store.model_tag);
    otherwise the statistics would be meaningless, so the app warns and uses plain cosine instead.
    Returns (gallery, warning or None).
    """
    plain = InMemoryGallery(rec["metric"], rec["threshold"], rec["top_k"], rec["min_margin"])
    mode = str(rec.get("score_norm", "none")).lower()
    if mode in ("none", "", "false"):
        return plain, None
    if mode != "asnorm":
        return plain, f"recognition.score_norm {mode!r} is unknown (none | asnorm) - using plain cosine"
    path = Path(resolve(rec.get("cohort", "")))
    if tag == "dummy":
        return plain, None  # dummy embedder: nothing to normalise
    try:
        with np.load(path) as data:
            cohort, cohort_tag = data["cohort"], str(data["model_tag"])
    except (OSError, KeyError, ValueError) as exc:
        return plain, (f"Score normalisation off: cannot read the cohort {path.name} ({type(exc).__name__}); "
                       "build it with: python -m smartattend.recognition.score_norm build-cohort")
    if cohort_tag != tag:
        return plain, (f"Score normalisation off: {path.name} was built for {cohort_tag.split(':')[0]}, "
                       f"not for {tag.split(':')[0]} - rebuild it (score_norm build-cohort)")
    margin = float(rec.get("norm_min_margin", 0.5))
    gallery = InMemoryGallery(
        "cosine", float(rec["norm_threshold"]), rec["top_k"], margin, cohort=cohort,
        cohort_k=int(rec.get("cohort_k", 100)),
        score_unit=margin / float(rec["min_margin"]) if float(rec["min_margin"]) > 0 else 10.0,
    )
    logger.info("AS-norm scoring: %d cohort identities, k=%s, threshold %.2f", len(cohort), gallery.cohort_k,
                gallery.threshold)
    return gallery, None


class _ScoreLog:
    """Appends one CSV row per face per frame: the raw scores behind each decision (app.debug_scores_csv)."""

    HEADER = ("time", "track_id", "best_id", "best_score", "second_score", "det_score", "sharpness", "shown_id")

    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        self._file = open(path, "a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        if new:
            self._writer.writerow(self.HEADER)

    def write(self, now: datetime, face: FaceResult, ranked: list, sharpness: float | None) -> None:
        best = ranked[0] if ranked else (None, None, None)
        second = ranked[1][0] if len(ranked) > 1 else None
        self._writer.writerow([now.isoformat(timespec="milliseconds"), face.track_id, best[1], _r(best[0]),
                               _r(second), _r(face.det_score), _r(sharpness), face.employee_id])

    def close(self) -> None:
        self._file.close()


def _r(x: float | None) -> float | None:
    return None if x is None else round(float(x), 4)


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0