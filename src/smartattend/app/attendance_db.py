"""Attendance, emotion and security-event tables (issue #48, TV4 plan section 4.6) in app_data/smartattend.db.

The file is shared with Hung's FaceDatabase, which owns `employees` and `embeddings`.
- attendance:     one row per check-in (written by the pipeline);
- emotion_log:    an identified employee's emotion, at most one row per `app.emotion_log_seconds`
                  (written by the pipeline; read by Bui Tien Hung's trend dashboard, #41);
- unknown_events: unknown visitors and spoof attempts (Kien's innovation, #53; written by app/alerts.py,
                  read by the History window and the Excel report).
`employee_id` is the employee code ("EMP001") that the gallery returns; no foreign key yet.
Timestamps are local "YYYY-MM-DD HH:MM:SS", so they sort and compare as text.
The pipeline writes from the video thread and the window reads from the GUI thread,
so the connection is shared across threads and every call takes a lock.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import date, datetime, time, timedelta
from pathlib import Path

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
EVENT_TYPES = ("unknown", "spoof_attempt")

SCHEMA = """
CREATE TABLE IF NOT EXISTS attendance (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id    TEXT NOT NULL,
    timestamp      TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    match_score    REAL,
    liveness_score REAL,
    emotion        TEXT
);
CREATE INDEX IF NOT EXISTS idx_attendance_employee_time ON attendance (employee_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_attendance_time ON attendance (timestamp);

CREATE TABLE IF NOT EXISTS emotion_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    emotion     TEXT NOT NULL,
    confidence  REAL
);
CREATE INDEX IF NOT EXISTS idx_emotion_employee_time ON emotion_log (employee_id, timestamp);

CREATE TABLE IF NOT EXISTS unknown_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    visitor_key   INTEGER NOT NULL,
    timestamp     TEXT NOT NULL,
    event_type    TEXT NOT NULL CHECK (event_type IN ('unknown', 'spoof_attempt')),
    snapshot_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_unknown_time ON unknown_events (timestamp);
"""


def _fmt(ts: datetime | None) -> str:
    return (ts or datetime.now()).strftime(TIME_FORMAT)


class AttendanceDB:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        # Writes happen on the video thread: with the default journal every commit waits for the disk
        # (~4 ms median, up to 10 ms on the demo laptop, a visible hitch in a 30 ms frame); WAL with
        # synchronous=NORMAL commits in ~0.06 ms and lets the GUI read while the pipeline writes.
        # NORMAL can lose the last commit on a power cut, never corrupts the file. ":memory:" ignores WAL.
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)

    def _insert(self, sql: str, params: tuple) -> int:
        with self._lock, self._conn:
            return self._conn.execute(sql, params).lastrowid

    def _query(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    # ---- attendance --------------------------------------------------------------------

    def log_attendance(
        self,
        employee_id: str,
        match_score: float | None = None,
        liveness_score: float | None = None,
        emotion: str | None = None,
        timestamp: datetime | None = None,
    ) -> int:
        """Insert one check-in and return its row id."""
        return self._insert(
            "INSERT INTO attendance (employee_id, timestamp, match_score, liveness_score, emotion) "
            "VALUES (?, ?, ?, ?, ?)",
            (employee_id, _fmt(timestamp), match_score, liveness_score, emotion),
        )

    def last_checkin(self, employee_id: str) -> datetime | None:
        [(last,)] = self._query("SELECT MAX(timestamp) FROM attendance WHERE employee_id = ?", (employee_id,))
        return datetime.strptime(last, TIME_FORMAT) if last else None

    def today_list(self, day: date | None = None) -> list[tuple[datetime, str]]:
        """(timestamp, employee_id) of every check-in on `day` (default today), newest first."""
        start = datetime.combine(day or date.today(), time.min)
        rows = self._query(
            "SELECT timestamp, employee_id FROM attendance WHERE timestamp >= ? AND timestamp < ? "
            "ORDER BY timestamp DESC, id DESC",
            (_fmt(start), _fmt(start + timedelta(days=1))),
        )
        return [(datetime.strptime(ts, TIME_FORMAT), employee_id) for ts, employee_id in rows]

    def attendance_between(
        self, start: datetime, end: datetime
    ) -> list[tuple[datetime, str, float | None, float | None, str | None]]:
        """(timestamp, employee_id, match_score, liveness_score, emotion) with start <= timestamp < end, oldest first."""
        rows = self._query(
            "SELECT timestamp, employee_id, match_score, liveness_score, emotion FROM attendance "
            "WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp, id",
            (_fmt(start), _fmt(end)),
        )
        return [(datetime.strptime(ts, TIME_FORMAT), *rest) for ts, *rest in rows]

    def first_checkins(self) -> dict[str, datetime]:
        """Each employee's first check-in ever (the report treats them as expected from that day on)."""
        rows = self._query("SELECT employee_id, MIN(timestamp) FROM attendance GROUP BY employee_id")
        return {employee_id: datetime.strptime(ts, TIME_FORMAT) for employee_id, ts in rows}

    # ---- emotion log (Bui Tien Hung's innovation, #41) -----------------------------------

    def log_emotion(
        self, employee_id: str, emotion: str, confidence: float | None = None, timestamp: datetime | None = None
    ) -> int:
        """Insert one emotion sample of an identified employee and return its row id."""
        return self._insert(
            "INSERT INTO emotion_log (employee_id, timestamp, emotion, confidence) VALUES (?, ?, ?, ?)",
            (employee_id, _fmt(timestamp), emotion, confidence),
        )

    def get_emotion_logs(
        self, employee_id: str | None = None, since: datetime | None = None
    ) -> list[tuple[datetime, str, str, float | None]]:
        sql = "SELECT timestamp, employee_id, emotion, confidence FROM emotion_log WHERE 1=1"
        params = []
        if employee_id:
            sql += " AND employee_id = ?"
            params.append(employee_id)
        if since:
            sql += " AND timestamp >= ?"
            params.append(_fmt(since))
        sql += " ORDER BY timestamp ASC"
        rows = self._query(sql, tuple(params))
        return [(datetime.strptime(ts, TIME_FORMAT), emp, emo, conf) for ts, emp, emo, conf in rows]

    def get_logged_employees(self) -> list[str]:
        rows = self._query("SELECT DISTINCT employee_id FROM emotion_log ORDER BY employee_id", ())
        return [r[0] for r in rows if r[0]]

    # ---- security events (Kien's innovation) ----

    def log_unknown(
        self,
        visitor_key: int,
        event_type: str = "unknown",
        snapshot_path: str | Path | None = None,
        timestamp: datetime | None = None,
    ) -> int:
        """Insert one unknown-visitor or spoof-attempt event and return its row id."""
        if event_type not in EVENT_TYPES:
            raise ValueError(f"event_type must be one of {EVENT_TYPES}, got {event_type!r}")
        return self._insert(
            "INSERT INTO unknown_events (visitor_key, timestamp, event_type, snapshot_path) VALUES (?, ?, ?, ?)",
            (int(visitor_key), _fmt(timestamp), event_type, str(snapshot_path) if snapshot_path else None),
        )

    def unknown_events_between(self, start: datetime, end: datetime) -> list[tuple[datetime, str, int, str | None]]:
        """(timestamp, event_type, visitor_key, snapshot_path) with start <= timestamp < end, oldest first."""
        rows = self._query(
            "SELECT timestamp, event_type, visitor_key, snapshot_path FROM unknown_events "
            "WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp, id",
            (_fmt(start), _fmt(end)),
        )
        return [(datetime.strptime(ts, TIME_FORMAT), *rest) for ts, *rest in rows]

    def max_visitor_key(self) -> int:
        [(key,)] = self._query("SELECT MAX(visitor_key) FROM unknown_events")
        return int(key or 0)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
