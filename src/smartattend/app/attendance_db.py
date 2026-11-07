"""Attendance, emotion and security-event tables (issue #48, TV4 plan section 4.6).

Shares app_data/smartattend.db with Hung's FaceDatabase, which owns the `employees` and
`embeddings` tables. These tables only reference employees by ID.

`employee_id` is TEXT for now and stores the employee code ("EMP001"), the value that
InMemoryGallery and FaceDatabase.identify() return. Hung's `employees.id` is an INTEGER
primary key; whether to store that instead (with a FOREIGN KEY) is still to be agreed,
so there is no foreign key yet.

All timestamps are local time "YYYY-MM-DD HH:MM:SS", the format of
datetime('now', 'localtime'), so they sort and compare as text.

The pipeline writes from the video thread while the window reads from the GUI thread:
the connection is shared across threads and every call takes a lock.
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
"""


def _fmt(ts: datetime | None) -> str:
    return (ts or datetime.now()).strftime(TIME_FORMAT)


def _parse(text: str) -> datetime:
    return datetime.strptime(text, TIME_FORMAT)


class AttendanceDB:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)

    def _insert(self, sql: str, params: tuple) -> int:
        with self._lock, self._conn:
            return int(self._conn.execute(sql, params).lastrowid)

    def _query(self, sql: str, params: tuple) -> list[tuple]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    # ---- attendance ----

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
        rows = self._query("SELECT MAX(timestamp) FROM attendance WHERE employee_id = ?", (employee_id,))
        return _parse(rows[0][0]) if rows and rows[0][0] else None

    def today_list(self, day: date | None = None) -> list[tuple[datetime, str]]:
        """(timestamp, employee_id) of every check-in on `day` (default today), newest first."""
        day = day or date.today()
        start = datetime.combine(day, time.min)
        rows = self._query(
            "SELECT timestamp, employee_id FROM attendance WHERE timestamp >= ? AND timestamp < ? "
            "ORDER BY timestamp DESC, id DESC",
            (_fmt(start), _fmt(start + timedelta(days=1))),
        )
        return [(_parse(ts), employee_id) for ts, employee_id in rows]

    # ---- emotion log (Hung TV3's innovation) ----

    def log_emotion(
        self, employee_id: str, emotion: str, confidence: float | None = None, timestamp: datetime | None = None
    ) -> int:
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
        return [(_parse(ts), emp, emo, conf) for ts, emp, emo, conf in rows]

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
        if event_type not in EVENT_TYPES:
            raise ValueError(f"event_type must be one of {EVENT_TYPES}, got {event_type!r}")
        return self._insert(
            "INSERT INTO unknown_events (visitor_key, timestamp, event_type, snapshot_path) VALUES (?, ?, ?, ?)",
            (int(visitor_key), _fmt(timestamp), event_type, str(snapshot_path) if snapshot_path else None),
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
