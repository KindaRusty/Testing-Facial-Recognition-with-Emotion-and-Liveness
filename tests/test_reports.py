"""Excel attendance report (Kien's innovation, #53): Late column, absences, security events, and
'report matches the DB' from the TV4 plan section 5 evaluation table."""

from datetime import date, datetime, time

import pandas as pd
import pytest

from smartattend.app.attendance_db import AttendanceDB
from smartattend.app.reports import SHEETS, build_report, default_filename, export_report, parse_time, summary

EMPLOYEES = {"EMP001": "John Smith", "EMP002": "Jane Doe"}
MON, TUE, WED = date(2026, 11, 16), date(2026, 11, 17), date(2026, 11, 18)
SAT, SUN = date(2026, 11, 21), date(2026, 11, 22)


def at(day, hh, mm, ss=0):
    return datetime.combine(day, time(hh, mm, ss))


@pytest.fixture
def db():
    db = AttendanceDB()
    db.log_attendance("EMP001", 0.91, 0.97, "happy", timestamp=at(MON, 8, 45))
    db.log_attendance("EMP001", 0.88, 0.95, "neutral", timestamp=at(MON, 13, 0))  # second check-in, same day
    db.log_attendance("EMP002", 0.80, 0.99, "sad", timestamp=at(MON, 9, 12, 30))  # 12 minutes late
    db.log_attendance("EMP001", 0.90, 0.96, None, timestamp=at(TUE, 9, 0))  # exactly on time: not late
    db.log_unknown(1, "unknown", "app_data/unknown/a.jpg", timestamp=at(TUE, 10, 0))
    db.log_unknown(2, "spoof_attempt", None, timestamp=at(WED, 11, 0))
    return db


def test_attendance_sheet_one_row_per_employee_per_day_with_late(db):
    sheets = build_report(db, MON, WED, EMPLOYEES, "09:00", today=WED)
    att = sheets["Attendance"]
    assert att[["Date", "Employee ID", "First check-in", "Late", "Minutes late", "Check-ins"]].values.tolist() == [
        [MON, "EMP001", "08:45:00", "No", 0, 2],
        [MON, "EMP002", "09:12:30", "Yes", 12, 1],
        [TUE, "EMP001", "09:00:00", "No", 0, 1],
    ]
    assert att.loc[0, "Name"] == "John Smith" and att.loc[0, "Emotion"] == "happy"
    assert att.loc[0, "Match score"] == 0.91  # the first check-in's scores


def test_absences_only_on_working_days_from_the_first_checkin(db):
    sheets = build_report(db, MON, SUN, EMPLOYEES, "09:00", today=SUN)
    rows = sheets["Absences"][["Date", "Employee ID"]].values.tolist()
    # EMP002 absent Tue-Fri; EMP001 absent Wed-Fri; no weekend rows
    assert rows == [[TUE, "EMP002"], [WED, "EMP001"], [WED, "EMP002"],
                    [date(2026, 11, 19), "EMP001"], [date(2026, 11, 19), "EMP002"],
                    [date(2026, 11, 20), "EMP001"], [date(2026, 11, 20), "EMP002"]]
    assert all(d.weekday() < 5 for d in sheets["Absences"]["Date"])


def test_no_absences_in_the_future_or_before_registration(db):
    sheets = build_report(db, MON, SUN, {**EMPLOYEES, "EMP003": "New Hire"}, today=TUE)
    absences = sheets["Absences"][["Date", "Employee ID"]].values.tolist()
    assert absences == [[TUE, "EMP002"], [TUE, "EMP003"]]  # EMP003 never checked in: expected from today


def test_unknown_ids_in_the_db_still_appear(db):
    sheets = build_report(db, MON, MON, {}, today=MON)  # gallery empty (app restarted)
    assert sheets["Attendance"]["Name"].tolist() == ["EMP001", "EMP002"]


def test_security_events_sheet(db):
    sec = build_report(db, MON, WED, EMPLOYEES, today=WED)["Security events"]
    assert sec.values.tolist() == [
        ["2026-11-17 10:00:00", "Unknown visitor", 1, "app_data/unknown/a.jpg"],
        ["2026-11-18 11:00:00", "Spoof attempt", 2, ""],
    ]


def test_date_range_is_inclusive_and_filters(db):
    sheets = build_report(db, TUE, TUE, EMPLOYEES, today=WED)
    assert sheets["Attendance"]["Date"].tolist() == [TUE]
    assert len(sheets["Security events"]) == 1


def test_end_before_start_is_rejected(db):
    with pytest.raises(ValueError):
        build_report(db, WED, MON)


def test_export_writes_three_sheets_that_match_the_db(db, tmp_path):
    sheets = build_report(db, MON, WED, EMPLOYEES, today=WED)
    path = export_report(tmp_path / "out" / "report", sheets)  # suffix added, folder created
    assert path.suffix == ".xlsx" and path.exists()
    book = pd.read_excel(path, sheet_name=None)
    assert tuple(book) == SHEETS
    assert len(book["Attendance"]) == 3 and book["Attendance"]["Late"].tolist() == ["No", "Yes", "No"]
    assert book["Security events"]["Event"].tolist() == ["Unknown visitor", "Spoof attempt"]
    # every check-in in the DB is counted once
    assert book["Attendance"]["Check-ins"].sum() == len(db._query("SELECT id FROM attendance"))


def test_empty_database_exports_empty_sheets(tmp_path):
    sheets = build_report(AttendanceDB(), MON, WED, {}, today=WED)
    path = export_report(tmp_path / "empty.xlsx", sheets)
    book = pd.read_excel(path, sheet_name=None)
    assert all(len(frame) == 0 for frame in book.values())
    assert summary(sheets) == "0 check-ins (0 late), 0 absences, 0 security events"


def test_summary_and_helpers(db):
    sheets = build_report(db, MON, WED, EMPLOYEES, today=WED)
    assert summary(sheets) == "3 check-ins (1 late), 3 absences, 2 security events"
    assert parse_time("08:30") == time(8, 30) and parse_time(time(7, 0)) == time(7, 0)
    assert default_filename(MON, WED) == "attendance_20261116_20261118.xlsx"


def test_db_range_queries(db):
    rows = db.attendance_between(at(MON, 0, 0), at(TUE, 0, 0))
    assert [r[1] for r in rows] == ["EMP001", "EMP002", "EMP001"]  # oldest first
    assert db.first_checkins() == {"EMP001": at(MON, 8, 45), "EMP002": at(MON, 9, 12, 30)}
    assert db.max_visitor_key() == 2 and AttendanceDB().max_visitor_key() == 0
    assert [e[1] for e in db.unknown_events_between(at(MON, 0, 0), at(SAT, 0, 0))] == ["unknown", "spoof_attempt"]
