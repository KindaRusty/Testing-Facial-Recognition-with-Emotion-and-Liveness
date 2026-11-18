"""Attendance decision logic (issue #48, TV4 plan section 4.5). Pure Python, no Qt, no database.

A check-in is logged only when the SAME track satisfies all of:
  1. liveness REAL for `live_frames_required` (8) consecutive frames - one SPOOF frame resets it;
  2. identified as the same employee in >= `votes_required` (5) of the last `vote_window` (8) frames,
     including the current frame;
  3. that employee has no check-in within the last `cooldown_minutes` (30).
Rule 3 also consults the database (via `last_checkin`), so restarting the app does not
log everybody a second time.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable


@dataclass
class _TrackState:
    votes: deque  # employee_id (or None) per recent frame
    live_streak: int = 0
    mismatch: int = 0  # consecutive frames whose face no longer matches the track's voted identity


@dataclass
class AttendanceDecider:
    live_frames_required: int = 8
    vote_window: int = 8
    votes_required: int = 5
    cooldown_minutes: float = 30
    switch_frames: int = 2  # this many mismatching frames in a row -> a different person took over the track
    # employee_id -> time of the last stored check-in (AttendanceDB.last_checkin), or None
    last_checkin: Callable[[str], datetime | None] | None = None
    _tracks: dict[int, _TrackState] = field(default_factory=dict, init=False, repr=False)
    _last: dict[str, datetime] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], last_checkin: Callable[[str], datetime | None] | None = None):
        app = cfg["app"]
        return cls(
            live_frames_required=int(app["live_frames_required"]),
            vote_window=int(app["attendance_vote_window"]),
            votes_required=int(app["attendance_votes_required"]),
            cooldown_minutes=float(app["attendance_cooldown_minutes"]),
            switch_frames=int(app["track_switch_frames"]),
            last_checkin=last_checkin,
        )

    def update(self, track_id: int, is_real: bool, employee_id: str | None, now: datetime) -> str | None:
        """Feed one frame of one track. Return the employee_id to log now, or None."""
        state = self._tracks.get(track_id)
        if state is None:
            state = self._tracks[track_id] = _TrackState(deque(maxlen=self.vote_window))
        if not is_real:
            state.live_streak = 0
            state.votes.append(None)
            return None
        state.live_streak += 1
        state.votes.append(employee_id)
        if state.live_streak < self.live_frames_required:
            return None

        winner = self.voted_identity(track_id)
        if winner is None or winner != employee_id:  # the face on this very frame must be the winner too
            return None
        if self.checked_in_at(winner, now) is not None:
            return None
        self._last[winner] = now
        return winner

    def checked_in_at(self, employee_id: str | None, now: datetime) -> datetime | None:
        """Time of this employee's check-in if it is still inside the cooldown window."""
        if employee_id is None:
            return None
        last = self._last.get(employee_id)
        if last is None and self.last_checkin is not None:
            last = self.last_checkin(employee_id)
            if last is not None:
                self._last[employee_id] = last
        if last is not None and now - last < timedelta(minutes=self.cooldown_minutes):
            return last
        return None

    def voted_identity(self, track_id: int) -> str | None:
        """Employee who wins >= votes_required of this track's recent frames, else None.

        Same vote as rule 2, reused for the on-screen label so it does not change every frame.
        """
        state = self._tracks.get(track_id)
        if state is None:
            return None
        counts = Counter(v for v in state.votes if v is not None).most_common(1)
        if not counts or counts[0][1] < self.votes_required:
            return None
        return counts[0][0]

    def note_mismatch(self, track_id: int, mismatched: bool) -> bool:
        """Count frames where the face no longer matches the track's identity.

        After `switch_frames` in a row the track is forgotten (votes and REAL streak), so a
        newcomer who inherited the track from the IoU tracker never shows or logs the old
        person. Returns True when the track was reset. One bad frame (head turn) is tolerated.
        """
        state = self._tracks.get(track_id)
        if state is None:
            return False
        state.mismatch = state.mismatch + 1 if mismatched else 0
        if state.mismatch < self.switch_frames:
            return False
        self.forget(track_id)
        return True

    def forget(self, track_id: int) -> None:
        """Drop the state of a track that left the frame."""
        self._tracks.pop(track_id, None)
