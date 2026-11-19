"""Attendance report export (Kien's innovation, issue #53; TV4 plan section 5). No Qt.

`build_report()` turns the database into three tables for a date range, and `export_report()` writes
them to an Excel workbook (pandas + openpyxl), one sheet each:

- Attendance:      one row per employee per day: first check-in, Late (after `work_start_time`),
                   minutes late, number of check-ins, and the first check-in's scores and emotion;
- Absences:        every working day (Mon-Fri, up to today) an expected employee has no check-in;
- Security events: unknown visitors and spoof attempts from `unknown_events`, with their snapshots.

Who is expected on a day: an employee is expected from their first check-in ever. A registered
employee with no check-in yet is expected from today (the app's gallery keeps no registration date).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .attendance_db import AttendanceDB

SHEETS = ("Attendance", "Absences", "Security events")
ATTENDANCE_COLUMNS = ["Date", "Employee ID", "Name", "First check-in", "Late", "Minutes late", "Check-ins",
                      "Match score", "Liveness score", "Emotion"]
ABSENCE_COLUMNS = ["Date", "Weekday", "Employee ID", "Name"]
SECURITY_COLUMNS = ["Time", "Event", "Visitor", "Snapshot"]
EVENT_NAMES = {"unknown": "Unknown visitor", "spoof_attempt": "Spoof attempt"}


def parse_time(text: str | time) -> time:
    """'09:00' -> time(9, 0)."""
    return text if isinstance(text, time) else datetime.strptime(str(text).strip(), "%H:%M").time()


def build_report(
    db: AttendanceDB,
    start: date,
    end: date,
    employees: Mapping[str, str] | None = None,
    work_start: time | str = "09:00",
    today: date | None = None,
) -> dict[str, pd.DataFrame]:
    """The three report tables for start..end (both days included). `employees`: employee_id -> name."""
    if end < start:
        raise ValueError(f"The end date {end} is before the start date {start}")
    work_start = parse_time(work_start)
    today = today or date.today()
    names = dict(employees or {})
    begin, stop = datetime.combine(start, time.min), datetime.combine(end + timedelta(days=1), time.min)

    def name_of(employee_id: str) -> str:
        return names.get(employee_id) or employee_id

    # ---- Attendance: first check-in per employee per day ----
    days: dict[tuple[date, str], list] = {}
    for ts, employee_id, match, live, emotion in db.attendance_between(begin, stop):
        days.setdefault((ts.date(), employee_id), []).append((ts, match, live, emotion))
    rows = []
    for (day, employee_id), checkins in sorted(days.items()):
        first, match, live, emotion = checkins[0]
        late_by = (datetime.combine(day, first.time()) - datetime.combine(day, work_start)).total_seconds() / 60
        rows.append([day, employee_id, name_of(employee_id), first.strftime("%H:%M:%S"),
                     "Yes" if late_by > 0 else "No", int(late_by) if late_by > 0 else 0, len(checkins),
                     _round(match), _round(live), emotion or ""])
    attendance = pd.DataFrame(rows, columns=ATTENDANCE_COLUMNS)

    # ---- Absences: expected employees without a check-in on a working day ----
    expected_from = {employee_id: ts.date() for employee_id, ts in db.first_checkins().items()}
    for employee_id in names:
        expected_from.setdefault(employee_id, today)
    present = set(days)
    rows = []
    day = start
    while day <= min(end, today):
        if day.weekday() < 5:  # Monday..Friday
            for employee_id in sorted(expected_from):
                if expected_from[employee_id] <= day and (day, employee_id) not in present:
                    rows.append([day, day.strftime("%A"), employee_id, name_of(employee_id)])
        day += timedelta(days=1)
    absences = pd.DataFrame(rows, columns=ABSENCE_COLUMNS)

    # ---- Security events ----
    rows = [[ts.strftime("%Y-%m-%d %H:%M:%S"), EVENT_NAMES.get(event, event), key, snapshot or ""]
            for ts, event, key, snapshot in db.unknown_events_between(begin, stop)]
    security = pd.DataFrame(rows, columns=SECURITY_COLUMNS)

    return dict(zip(SHEETS, (attendance, absences, security)))


def export_report(path: str | Path, sheets: Mapping[str, pd.DataFrame]) -> Path:
    """Write the tables to an .xlsx workbook (one sheet each, bold header, fitted column widths)."""
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        path = path.with_suffix(".xlsx")
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "A2"
            for i, column in enumerate(frame.columns, start=1):
                values = [str(column), *(str(v) for v in frame[column].tolist())]
                sheet.column_dimensions[sheet.cell(row=1, column=i).column_letter].width = min(
                    60, max(len(v) for v in values) + 2)
    return path


def summary(sheets: Mapping[str, pd.DataFrame]) -> str:
    """One line for the GUI, e.g. '12 check-ins (3 late), 4 absences, 2 security events'."""
    attendance = sheets["Attendance"]
    late = int((attendance["Late"] == "Yes").sum()) if len(attendance) else 0
    return (f"{len(attendance)} check-ins ({late} late), {len(sheets['Absences'])} absences, "
            f"{len(sheets['Security events'])} security events")


def default_filename(start: date, end: date) -> str:
    return f"attendance_{start:%Y%m%d}_{end:%Y%m%d}.xlsx"


def _round(x: float | None) -> float | None:
    return None if x is None else round(float(x), 3)
