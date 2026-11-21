"""History and Export-report windows (Kien's innovation, issue #53).

- HistoryDialog: check-ins and security events (unknown visitors, spoof attempts) for a date range,
  with the snapshot of the selected security event.
- ExportReportDialog: date range + work start time -> Excel report (app/reports.py).
Both only read the database; they never run a model.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable

from PyQt5.QtCore import QDate, Qt, QTime
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QDateEdit,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from smartattend.common.config import resolve

from .reports import build_report, default_filename, export_report, parse_time, summary

NameOf = Callable[[str], "str | None"]
SNAPSHOT_PREVIEW = 220


def _qdate(d: date) -> QDate:
    return QDate(d.year, d.month, d.day)


def _pydate(q: QDate) -> date:
    return date(q.year(), q.month(), q.day())


def _date_edit(d: date) -> QDateEdit:
    edit = QDateEdit(_qdate(d))
    edit.setCalendarPopup(True)
    edit.setDisplayFormat("yyyy-MM-dd")
    edit.setMinimumWidth(120)  # room for the full date next to the calendar arrow
    return edit


def _table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    return table


def _fill(table: QTableWidget, rows: list[list[Any]]) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.setItem(r, c, QTableWidgetItem("" if value is None else str(value)))


def _score(x: float | None) -> str:
    return "" if x is None else f"{x:.2f}"


class HistoryDialog(QDialog):
    ATTENDANCE_HEADERS = ["Time", "Employee ID", "Name", "Match", "Liveness", "Emotion"]
    SECURITY_HEADERS = ["Time", "Event", "Visitor", "Snapshot"]

    def __init__(self, attendance_db: Any, name_of: NameOf, days: int = 7, today: date | None = None, parent=None):
        super().__init__(parent)
        self.attendance_db = attendance_db
        self.name_of = name_of
        self.setWindowTitle("SmartAttend - History")
        self.resize(820, 520)
        today = today or date.today()

        self.from_edit = _date_edit(today - timedelta(days=days - 1))
        self.to_edit = _date_edit(today)
        refresh = QPushButton("Show")
        refresh.clicked.connect(self.refresh)
        top = QHBoxLayout()
        for widget in (QLabel("From"), self.from_edit, QLabel("To"), self.to_edit, refresh):
            top.addWidget(widget)
        top.addStretch()

        self.attendance_table = _table(self.ATTENDANCE_HEADERS)
        self.security_table = _table(self.SECURITY_HEADERS)
        self.security_table.itemSelectionChanged.connect(self._show_snapshot)
        self.snapshot_label = QLabel("Select an event to see its snapshot")
        self.snapshot_label.setAlignment(Qt.AlignCenter)
        self.snapshot_label.setFixedWidth(SNAPSHOT_PREVIEW + 20)
        self.snapshot_label.setWordWrap(True)
        security_page = QWidget()
        security_layout = QHBoxLayout(security_page)
        security_layout.addWidget(self.security_table, stretch=1)
        security_layout.addWidget(self.snapshot_label)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.attendance_table, "Attendance")
        self.tabs.addTab(security_page, "Security events")
        self.summary_label = QLabel("")
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        bottom = QHBoxLayout()
        bottom.addWidget(self.summary_label, stretch=1)
        bottom.addWidget(close)

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addWidget(self.tabs, stretch=1)
        root.addLayout(bottom)
        self._snapshots: list[str | None] = []
        self.refresh()

    def date_range(self) -> tuple[datetime, datetime]:
        start, end = _pydate(self.from_edit.date()), _pydate(self.to_edit.date())
        if end < start:
            start, end = end, start
        return datetime.combine(start, time.min), datetime.combine(end + timedelta(days=1), time.min)

    def refresh(self) -> None:
        if self.attendance_db is None:
            self.summary_label.setText("No attendance database attached")
            return
        begin, stop = self.date_range()
        checkins = self.attendance_db.attendance_between(begin, stop)[::-1]  # newest first
        _fill(self.attendance_table, [
            [f"{ts:%Y-%m-%d %H:%M:%S}", employee_id, self.name_of(employee_id) or "", _score(match), _score(live),
             emotion or ""]
            for ts, employee_id, match, live, emotion in checkins
        ])
        events = self.attendance_db.unknown_events_between(begin, stop)[::-1]
        _fill(self.security_table, [
            [f"{ts:%Y-%m-%d %H:%M:%S}", "Unknown visitor" if event == "unknown" else "Spoof attempt", f"#{key}",
             Path(snapshot).name if snapshot else ""]
            for ts, event, key, snapshot in events
        ])
        self._snapshots = [snapshot for *_, snapshot in events]
        spoofs = sum(1 for _, event, _, _ in events if event == "spoof_attempt")
        self.summary_label.setText(f"{len(checkins)} check-ins · {len(events) - spoofs} unknown-visitor alerts · "
                                   f"{spoofs} spoof attempts")
        self.tabs.setTabText(1, f"Security events ({len(events)})")
        self.snapshot_label.setText("Select an event to see its snapshot")

    def _show_snapshot(self) -> None:
        rows = self.security_table.selectionModel().selectedRows()
        if not rows:
            return
        path = self._snapshots[rows[0].row()]
        pixmap = QPixmap(path) if path and Path(path).exists() else QPixmap()
        if pixmap.isNull():
            self.snapshot_label.setText("No snapshot saved")
        else:
            self.snapshot_label.setPixmap(pixmap.scaled(SNAPSHOT_PREVIEW, SNAPSHOT_PREVIEW, Qt.KeepAspectRatio,
                                                        Qt.SmoothTransformation))


class ExportReportDialog(QDialog):
    def __init__(self, attendance_db: Any, employees: Callable[[], dict[str, str]], work_start: str = "09:00",
                 output_dir: str | Path = "app_data/reports", today: date | None = None, parent=None):
        super().__init__(parent)
        self.attendance_db = attendance_db
        self.employees = employees
        self.output_dir = resolve(output_dir) if not Path(output_dir).is_absolute() else Path(output_dir)
        self.today = today or date.today()
        self.exported_path: Path | None = None
        self.setWindowTitle("SmartAttend - Export attendance report")

        self.from_edit = _date_edit(self.today.replace(day=1))
        self.to_edit = _date_edit(self.today)
        start = parse_time(work_start)
        self.work_start_edit = QTimeEdit(QTime(start.hour, start.minute))
        self.work_start_edit.setDisplayFormat("HH:mm")
        form = QFormLayout()
        form.addRow("From", self.from_edit)
        form.addRow("To", self.to_edit)
        form.addRow("Late after", self.work_start_edit)

        self.result_label = QLabel("Sheets: Attendance (with Late), Absences, Security events")
        self.result_label.setWordWrap(True)
        self.export_button = QPushButton("Export to Excel...")
        self.export_button.clicked.connect(self._on_export)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.export_button)
        buttons.addWidget(close)

        root = QVBoxLayout(self)
        root.addLayout(form)
        root.addWidget(self.result_label)
        root.addLayout(buttons)

    def choose_path(self, suggested: Path) -> str:
        """Ask where to save (patched in tests)."""
        path, _ = QFileDialog.getSaveFileName(self, "Save attendance report", str(suggested), "Excel (*.xlsx)")
        return path

    def _on_export(self) -> None:
        start, end = _pydate(self.from_edit.date()), _pydate(self.to_edit.date())
        if end < start:
            self.result_label.setText("The 'To' date is before the 'From' date.")
            return
        path = self.choose_path(self.output_dir / default_filename(start, end))
        if not path:
            return
        self.export(start, end, path)

    def export(self, start: date, end: date, path: str | Path) -> Path | None:
        work_start = self.work_start_edit.time()
        try:
            sheets = build_report(self.attendance_db, start, end, self.employees(),
                                  time(work_start.hour(), work_start.minute()), today=self.today)
            self.exported_path = export_report(path, sheets)
        except (OSError, ValueError) as exc:  # e.g. the file is open in Excel
            self.result_label.setText(f"Export failed: {exc}")
            return None
        self.result_label.setText(f"Saved {self.exported_path.name}: {summary(sheets)}")
        return self.exported_path
