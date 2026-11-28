"""Security monitor: unknown-visitor and spoof-attempt alerts (Kien's innovation, issue #53). No Qt.

TV4 plan section 5. The pipeline calls `update(results, frame_bgr, now)` once per frame.

Unknown visitors
    A track is a stranger once its face stays REAL and unmatched ("unknown", not "Face unclear") for
    `unknown_alert_seconds`. Its embeddings over that time are averaged and compared with the
    visitors seen before (same metric as the face gallery, threshold `app.visitor_threshold`): a match
    reuses that visitor's `visitor_key`, otherwise a new key is created. The visitor threshold is
    stricter than recognition.threshold because it compares averaged webcam embeddings, which are
    far more alike than single dataset frames: at the recognition threshold (0.335) four different
    team members were merged into one visitor, at 0.70 none were (12 visits, 4 people). So one stranger standing in front
    of the camera for a minute (or leaving and coming back) is one visitor, not 900 events.
    A visitor raises at most one alert per `visitor_alert_cooldown_seconds`.

Spoof attempts
    A track that stays SPOOF for `spoof_alert_seconds` raises a `spoof_attempt` alert. The pipeline
    skips recognition for SPOOF faces, so there is no embedding to cluster: each attempt gets its
    own key, and alerts are at most one per `spoof_alert_cooldown_seconds` so one phone held up for
    a while (or re-detected under a new track) is one alert.

Every alert saves a snapshot (the face with some context) to `security_snapshot_dir` and a row to the
`unknown_events` table. Seconds rather than a frame count keep the behaviour the same at any FPS;
short gaps (< `grace_seconds`, detector flicker or one "Face unclear" frame) do not restart a streak.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable
from smartattend.common.config import resolve
from smartattend.common.metrics import l2_normalize, similarity_score

import logging
import cv2
import numpy as np
if TYPE_CHECKING:
    from .attendance_db import AttendanceDB
    from .pipeline import FaceResult

logger = logging.getLogger(__name__)

UNKNOWN_EVENT = "unknown"
SPOOF_EVENT = "spoof_attempt"
SNAPSHOT_CONTEXT = 0.5  # the snapshot adds this fraction of the box size on each side for better covering of the face and its context
@dataclass
class SecurityAlert:
    event_type: str  # "unknown" or "spoof_attempt"
    visitor_key: int
    timestamp: datetime
    track_id: int | None
    snapshot_path: Path | None = None
    new_visitor: bool = False  # first time this stranger is seen (unknown alerts only)
@dataclass
class _Visitor:
    key: int
    centroid: np.ndarray  # L2-normalised mean embedding
    n: int  # number of embeddings averaged into the centroid
    last_alert: datetime | None = None
@dataclass
class _TrackState:
    unknown_since: datetime | None = None
    last_unknown: datetime | None = None
    emb_sum: np.ndarray | None = None
    emb_n: int = 0
    visitor_key: int | None = None  # set once the track has been matched to a visitor
    spoof_since: datetime | None = None
    last_spoof: datetime | None = None
    spoof_reported: bool = False
    def reset_unknown(self) -> None:
        self.unknown_since = self.last_unknown = self.emb_sum = self.visitor_key = None
        self.emb_n = 0
    def reset_spoof(self) -> None:
        self.spoof_since = self.last_spoof = None
        self.spoof_reported = False

@dataclass
class SecuritySettings:
    metric: str = "cosine"
    threshold: float = 0.45  # app.visitor_threshold (falls back to recognition.threshold)
    unknown_alert_seconds: float = 3.0
    spoof_alert_seconds: float = 1.5
    visitor_alert_cooldown_seconds: float = 300.0
    spoof_alert_cooldown_seconds: float = 30.0
    grace_seconds: float = 0.5
    snapshot_dir: Path | None = None

    @classmethod

    def from_config(cls, cfg: dict[str, Any]) -> SecuritySettings:
        rec, app = cfg["recognition"], cfg["app"]
        snapshot_dir = app.get("security_snapshot_dir", "app_data/unknown")
        return cls(
            metric=rec["metric"],
            threshold=float(app.get("visitor_threshold", rec["threshold"])),
            unknown_alert_seconds=float(app.get("unknown_alert_seconds", 3.0)),
            spoof_alert_seconds=float(app.get("spoof_alert_seconds", 1.5)),
            visitor_alert_cooldown_seconds=float(app.get("visitor_alert_cooldown_seconds", 300.0)),
            spoof_alert_cooldown_seconds=float(app.get("spoof_alert_cooldown_seconds", 30.0)),
            snapshot_dir=resolve(snapshot_dir) if snapshot_dir else None,
        )


@dataclass
class SecurityMonitor:
    settings: SecuritySettings = field(default_factory=SecuritySettings)
    attendance_db: AttendanceDB | None = None

    def __post_init__(self) -> None:
        s = self.settings
        # Gallery convention: similarity_score is "higher = more similar" for both metrics
        self.min_score = s.threshold if s.metric == "cosine" else -s.threshold
        self._tracks: dict[int, _TrackState] = {}
        self._visitors: list[_Visitor] = []
        self._last_spoof_alert: datetime | None = None
        # Keys keep growing across app restarts, so old rows in unknown_events are never mixed up
        self._next_key = (self.attendance_db.max_visitor_key() + 1) if self.attendance_db is not None else 1

    @property
    def n_visitors(self) -> int:
        return len(self._visitors)

    def forget(self, track_ids: Iterable[int]) -> None:
        """Drop the state of tracks that left the frame (the visitors themselves are kept)."""
        for track_id in track_ids:
            self._tracks.pop(track_id, None)

    def update(self, results: list[FaceResult], frame_bgr: np.ndarray | None, now: datetime) -> list[SecurityAlert]:
        """Advance every track by one frame; set `visitor_key` / `alert` on the results and return new alerts."""
        alerts: list[SecurityAlert] = []
        for result in results:
            state = self._tracks.setdefault(result.track_id if result.track_id is not None else -1, _TrackState())
            if result.status == "spoof":
                state.reset_unknown()
                alert = self._on_spoof(state, result, frame_bgr, now)
            else:
                if state.last_spoof is not None and self._gap(state.last_spoof, now):
                    state.reset_spoof()
                alert = None
                if result.status == "known":
                    state.reset_unknown()
                elif not result.unclear and result.embedding is not None:
                    alert = self._on_unknown(state, result, frame_bgr, now)
                # an unclear frame neither extends nor breaks the stranger streak (grace handles long gaps)
            result.visitor_key = state.visitor_key
            if alert is not None:
                result.alert = alert
                alerts.append(alert)
        return alerts

    # ---- strangers -----------------------------------------------------------------------

    def _on_unknown(self, state: _TrackState, result: FaceResult, frame_bgr, now: datetime) -> SecurityAlert | None:
        if state.unknown_since is None or self._gap(state.last_unknown, now):
            state.reset_unknown()
            state.unknown_since = now
        state.last_unknown = now
        # FaceEmbedder.embed already returns L2-normalised vectors, so no per-frame normalisation here
        emb = np.asarray(result.embedding, dtype=np.float32).reshape(-1)
        state.emb_sum = emb.copy() if state.emb_sum is None else state.emb_sum + emb
        state.emb_n += 1

        if state.visitor_key is not None:
            return None  # this track is already a known visitor: one decision per stay
        if (now - state.unknown_since).total_seconds() < self.settings.unknown_alert_seconds:
            return None

        # The mean's direction equals the sum's, so dividing by emb_n before normalising is not needed
        visitor, new = self._match_or_add(l2_normalize(state.emb_sum), state.emb_n)
        state.visitor_key = visitor.key
        last = visitor.last_alert
        if last is not None and (now - last).total_seconds() < self.settings.visitor_alert_cooldown_seconds:
            return None
        visitor.last_alert = now
        return self._raise(UNKNOWN_EVENT, visitor.key, result, frame_bgr, now, new_visitor=new)

    def _match_or_add(self, embedding: np.ndarray, n: int) -> tuple[_Visitor, bool]:
        """The best visitor at or above the threshold (centroid updated), else a new visitor."""
        if self._visitors:
            centroids = np.stack([v.centroid for v in self._visitors])
            scores = similarity_score(centroids, embedding[None, :], self.settings.metric)
            best = int(np.argmax(scores))
            if scores[best] >= self.min_score:
                visitor = self._visitors[best]
                visitor.centroid = l2_normalize(visitor.centroid * visitor.n + embedding * n)
                visitor.n += n
                return visitor, False
        visitor = _Visitor(self._take_key(), embedding, n)
        self._visitors.append(visitor)
        return visitor, True

    # ---- spoof attempts ------------------------------------------------------------------

    def _on_spoof(self, state: _TrackState, result: FaceResult, frame_bgr, now: datetime) -> SecurityAlert | None:
        if state.spoof_since is None or self._gap(state.last_spoof, now):
            state.reset_spoof()
            state.spoof_since = now
        state.last_spoof = now
        if state.spoof_reported:
            return None
        if (now - state.spoof_since).total_seconds() < self.settings.spoof_alert_seconds:
            return None
        state.spoof_reported = True
        last = self._last_spoof_alert
        if last is not None and (now - last).total_seconds() < self.settings.spoof_alert_cooldown_seconds:
            return None
        self._last_spoof_alert = now
        return self._raise(SPOOF_EVENT, self._take_key(), result, frame_bgr, now)

    # ---- helpers -------------------------------------------------------------------------

    def _gap(self, last: datetime | None, now: datetime) -> bool:
        return last is None or (now - last).total_seconds() > self.settings.grace_seconds

    def _take_key(self) -> int:
        key = self._next_key
        self._next_key += 1
        return key

    def _raise(self, event_type: str, key: int, result: FaceResult, frame_bgr, now: datetime,
               new_visitor: bool = False) -> SecurityAlert:
        snapshot = self._save_snapshot(event_type, key, result, frame_bgr, now)
        if self.attendance_db is not None:
            self.attendance_db.log_unknown(key, event_type, snapshot_path=snapshot, timestamp=now)
        logger.warning("Security alert: %s, visitor %d at %s", event_type, key, now.strftime("%H:%M:%S"))
        return SecurityAlert(event_type, key, now, result.track_id, snapshot, new_visitor)

    def _save_snapshot(self, event_type: str, key: int, result: FaceResult, frame_bgr, now: datetime) -> Path | None:
        folder = self.settings.snapshot_dir
        if folder is None:
            return None
        image = snapshot_crop(frame_bgr, result.box)
        if image is None and result.face is not None:
            image = cv2.cvtColor(np.ascontiguousarray(result.face), cv2.COLOR_RGB2BGR)
        if image is None:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{now:%Y%m%d_%H%M%S}_{event_type}_{key}.jpg"
        if not cv2.imwrite(str(path), image):
            logger.error("Could not save the security snapshot %s", path)
            return None
        return path


def snapshot_crop(frame_bgr: np.ndarray | None, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """The face box enlarged by SNAPSHOT_CONTEXT per side, clipped to the frame (None if empty)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    x, y, w, h = box
    pad_x, pad_y = int(w * SNAPSHOT_CONTEXT), int(h * SNAPSHOT_CONTEXT)
    height, width = frame_bgr.shape[:2]
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(width, x + w + pad_x), min(height, y + h + pad_y)
    if x1 <= x0 or y1 <= y0:
        return None
    return frame_bgr[y0:y1, x0:x1].copy()
