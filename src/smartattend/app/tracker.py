"""IoU face tracker (issue #48): gives each face a track_id that stays the same across frames.

Smoothing and voting must be per person, not per detection slot: the detector sorts
faces by confidence, so "face 0" can be a different person from one frame to the next.
A webcam at >= 10 FPS moves a face only a little between frames, so matching boxes by
overlap (IoU) is enough; no appearance model is needed. No Qt, no models.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import count

Box = tuple[int, int, int, int]  # x, y, w, h in frame pixels


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two (x, y, w, h) boxes, in [0, 1]."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    box: Box
    missed: int = 0  # consecutive frames without a matching detection


class IoUTracker:
    """Greedy IoU matching between the live tracks and this frame's detections.

    iou_threshold: minimum overlap for a detection to continue a track.
    max_missed: a track survives this many frames without a detection (detector flicker,
        a hand passing in front) before it is dropped; its id is then never reused.
    """

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 5):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self.removed: list[int] = []  # ids dropped by the last update(), for cache clean-up
        self._next_id = count(1)

    def update(self, boxes: list[Box]) -> list[int]:
        """Match `boxes` to tracks and return one track_id per box, in the same order."""
        pairs = sorted(
            (
                (iou(track.box, box), track_id, det)
                for track_id, track in self.tracks.items()
                for det, box in enumerate(boxes)
            ),
            reverse=True,
        )
        ids: list[int | None] = [None] * len(boxes)
        matched_tracks: set[int] = set()
        for overlap, track_id, det in pairs:
            if overlap < self.iou_threshold:
                break
            if track_id in matched_tracks or ids[det] is not None:
                continue
            ids[det] = track_id
            matched_tracks.add(track_id)

        self.removed = []
        for track_id, track in list(self.tracks.items()):
            if track_id in matched_tracks:
                continue
            track.missed += 1
            if track.missed > self.max_missed:
                del self.tracks[track_id]
                self.removed.append(track_id)

        for det, box in enumerate(boxes):
            if ids[det] is None:
                ids[det] = next(self._next_id)
                self.tracks[ids[det]] = Track(ids[det], box)
            else:
                track = self.tracks[ids[det]]
                track.box, track.missed = box, 0
        return ids  # type: ignore[return-value]  # every slot is filled above
