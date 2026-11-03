"""Attendance table (issue #48, TV4 plan section 4.6) in app_data/smartattend.db.

The file is shared with Hung's FaceDatabase, which owns `employees` and `embeddings`.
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
"""


def _fmt(ts: datetime | None) -> str:
    return (ts or datetime.now()).strftime(TIME_FORMAT)


class AttendanceDB:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)

    def _query(self, sql: str, params: tuple) -> list[tuple]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def log_attendance(
        self,
        employee_id: str,
        match_score: float | None = None,
        liveness_score: float | None = None,
        emotion: str | None = None,
        timestamp: datetime | None = None,
    ) -> int:
        """Insert one check-in and return its row id."""
        with self._lock, self._conn:
            return self._conn.execute(
                "INSERT INTO attendance (employee_id, timestamp, match_score, liveness_score, emotion) "
                "VALUES (?, ?, ?, ?, ?)",
                (employee_id, _fmt(timestamp), match_score, liveness_score, emotion),
            ).lastrowid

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

    def close(self) -> None:
        with self._lock:
            self._conn.close()
