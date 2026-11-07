"""Emotion trend analytics dashboard dialog embedded in PyQt5 (Issue #41).

Displays:
- Longitudinal 14-day Mood Index line plot with zero-threshold reference.
- Trailing 7-day emotion percentage distribution bar chart.
- Gentle wellness alert for employees with >= 3 consecutive negative days.
- Privacy and ethical disclosure note (opt-in / simulated demo data).
"""

from __future__ import annotations

from typing import Any

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from smartattend.common.interfaces import EMOTION_LABELS
from smartattend.emotion.trends import (
    detect_negative_streak,
    get_daily_mood_trends,
    get_weekly_distribution,
)

BAR_COLORS = {
    "happy": "#2ca02c",     # Green
    "surprise": "#17becf",  # Cyan
    "neutral": "#7f7f7f",   # Gray
    "sad": "#1f77b4",       # Blue
    "angry": "#d62728",     # Red
    "fear": "#9467bd",      # Purple
    "disgust": "#ff7f0e",   # Orange
}


class DashboardDialog(QDialog):
    def __init__(self, attendance_db: Any | None = None, parent=None):
        super().__init__(parent)
        self.attendance_db = attendance_db
        self.setWindowTitle("SmartAttend - Emotion Trend Analytics Dashboard")
        self.resize(850, 620)
        self._build_ui()
        self._load_employees()
        self.update_dashboard()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        # Header controls
        top = QHBoxLayout()
        title_label = QLabel("Emotion Trend Analytics")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c3e50;")
        top.addWidget(title_label)

        top.addStretch()

        top.addWidget(QLabel("View Employee:"))
        self.employee_combo = QComboBox()
        self.employee_combo.currentIndexChanged.connect(self.update_dashboard)
        top.addWidget(self.employee_combo)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.update_dashboard)
        top.addWidget(refresh_btn)

        root.addLayout(top)

        # Ethics and demo disclosure
        demo_notice = QLabel("Notice: Demo view populated with 14-day simulated workplace trends. Compliant with EU AI Act Art. 50 (Opt-in & Aggregates only).")
        demo_notice.setStyleSheet("font-size: 11px; color: #7f8c8d; font-style: italic;")
        root.addWidget(demo_notice)

        # Gentle Wellness Alert Banner
        self.alert_banner = QLabel("")
        self.alert_banner.setWordWrap(True)
        self.alert_banner.setStyleSheet(
            "background-color: #fff3cd; color: #856404; border: 1px solid #ffeeba; "
            "padding: 8px 12px; border-radius: 4px; font-weight: bold; font-size: 12px;"
        )
        self.alert_banner.hide()
        root.addWidget(self.alert_banner)

        # Matplotlib Figure Canvas
        self.figure = Figure(figsize=(8, 5), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        root.addWidget(self.canvas, stretch=1)

        # Bottom row
        bottom = QHBoxLayout()
        bottom.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        bottom.addWidget(close_btn)
        root.addLayout(bottom)

    def _load_employees(self) -> None:
        self.employee_combo.clear()
        self.employee_combo.addItem("All Employees (Company Average)", None)
        if self.attendance_db is not None and hasattr(self.attendance_db, "get_logged_employees"):
            for emp_id in self.attendance_db.get_logged_employees():
                self.employee_combo.addItem(f"Employee {emp_id}", emp_id)

    def update_dashboard(self) -> None:
        selected_emp = self.employee_combo.currentData()
        self.figure.clear()

        # Check negative streak alert
        if selected_emp and self.attendance_db is not None:
            has_alert, streak = detect_negative_streak(self.attendance_db, selected_emp, streak_days=3)
            if has_alert:
                self.alert_banner.setText(
                    f"Gentle Wellness Check: Employee {selected_emp} has shown negative mood "
                    f"indicators for {streak} consecutive active days. Consider scheduling an informal check-in."
                )
                self.alert_banner.show()
            else:
                self.alert_banner.hide()
        else:
            self.alert_banner.hide()

        # Compute Trends
        trends = get_daily_mood_trends(self.attendance_db, employee_id=selected_emp, days=14)
        distribution = get_weekly_distribution(self.attendance_db, employee_id=selected_emp, days=7)

        # Subplot 1: 14-Day Mood Index Line Plot
        ax1 = self.figure.add_subplot(2, 1, 1)
        dates = [t["day_label"] for t in trends]
        mood_vals = [t["mood_index"] for t in trends]

        ax1.axhline(0, color="#bdc3c7", linestyle="--", linewidth=1.2)
        ax1.plot(dates, mood_vals, marker="o", color="#2980b9", linewidth=2.0, markersize=5, label="Daily Mood Index")
        ax1.fill_between(dates, mood_vals, 0, where=[v >= 0 for v in mood_vals], color="#2ecc71", alpha=0.25)
        ax1.fill_between(dates, mood_vals, 0, where=[v < 0 for v in mood_vals], color="#e74c3c", alpha=0.25)

        ax1.set_title("Longitudinal Daily Mood Index (Past 14 Days)", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Mood Index (%)", fontsize=9)
        ax1.set_ylim(-105, 105)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.tick_params(axis="x", rotation=30, labelsize=8)
        ax1.tick_params(axis="y", labelsize=8)

        # Subplot 2: 7-Day Emotion Distribution Bar Chart
        ax2 = self.figure.add_subplot(2, 1, 2)
        emotions = [e.capitalize() for e in EMOTION_LABELS]
        percentages = [distribution.get(e, 0.0) for e in EMOTION_LABELS]
        colors = [BAR_COLORS.get(e, "#7f7f7f") for e in EMOTION_LABELS]

        bars = ax2.bar(emotions, percentages, color=colors, width=0.55)
        ax2.set_title("Weekly Emotion Distribution (Past 7 Days)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Percentage (%)", fontsize=9)
        ax2.set_ylim(0, max(max(percentages, default=10) + 15, 30))
        ax2.grid(axis="y", linestyle=":", alpha=0.6)
        ax2.tick_params(axis="both", labelsize=8)

        ax2.bar_label(bars, labels=[f"{h:.1f}%" if h > 0 else "" for h in percentages], padding=2, fontsize=8)

        self.figure.tight_layout()
        self.canvas.draw()
