"""Emotion trends analytics and longitudinal sentiment computation (Issue #41).

Implements:
- Daily Mood Index: %(happy + surprise) - %(angry + sad + fear + disgust).
- Trailing weekly emotion distributions across all 7 canonical classes.
- Longitudinal negative streak detection for gentle employee wellness check-ins.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from typing import Any

from smartattend.common.interfaces import EMOTION_LABELS

POSITIVE_EMOTIONS = {"happy", "surprise"}
NEGATIVE_EMOTIONS = {"angry", "sad", "fear", "disgust"}


def compute_mood_index(counts: dict[str, int]) -> float:
    """Calculate the Mood Index as a percentage in [-100.0, 100.0].

    Formula:
        Mood Index = ((happy + surprise) - (angry + sad + fear + disgust)) / total * 100
    Neutral contributes to total volume, dampening extremes toward 0%.
    """
    pos = sum(counts.get(e, 0) for e in POSITIVE_EMOTIONS)
    neg = sum(counts.get(e, 0) for e in NEGATIVE_EMOTIONS)
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    return float(round(((pos - neg) / total) * 100.0, 2))


def _extract_logs(
    db_or_logs: Any,
    employee_id: str | None = None,
    since: datetime | None = None,
) -> list[tuple[datetime, str, str, float | None]]:
    """Extract list of (timestamp, employee_id, emotion, confidence) tuples."""
    if hasattr(db_or_logs, "get_emotion_logs"):
        return db_or_logs.get_emotion_logs(employee_id=employee_id, since=since)
    return []


def get_daily_mood_trends(
    db_or_logs: Any,
    employee_id: str | None = None,
    days: int = 14,
    reference_date: date | None = None,
) -> list[dict[str, Any]]:
    """Return daily trend records over the specified number of days up to reference_date."""
    ref = reference_date or date.today()
    start_date = ref - timedelta(days=days - 1)
    since_dt = datetime.combine(start_date, datetime.min.time())

    logs = _extract_logs(db_or_logs, employee_id=employee_id, since=since_dt)

    # Group counts by calendar date string
    day_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for ts, emp, emo, _conf in logs:
        day_str = ts.strftime("%Y-%m-%d")
        day_counts[day_str][emo.lower()] += 1

    records: list[dict[str, Any]] = []
    for d_idx in range(days):
        current_day = start_date + timedelta(days=d_idx)
        day_str = current_day.strftime("%Y-%m-%d")
        counts = dict(day_counts.get(day_str, Counter()))
        total = sum(counts.values())
        mood_idx = compute_mood_index(counts)
        records.append({
            "date": day_str,
            "day_label": current_day.strftime("%a %d/%m"),
            "mood_index": mood_idx,
            "total_logs": total,
            "counts": counts,
        })
    return records


def get_weekly_distribution(
    db_or_logs: Any,
    employee_id: str | None = None,
    days: int = 7,
    reference_date: date | None = None,
) -> dict[str, float]:
    """Compute percentage breakdown across all 7 emotions over the trailing window."""
    ref = reference_date or date.today()
    start_date = ref - timedelta(days=days - 1)
    since_dt = datetime.combine(start_date, datetime.min.time())

    logs = _extract_logs(db_or_logs, employee_id=employee_id, since=since_dt)
    counts = Counter(emo.lower() for _ts, _emp, emo, _conf in logs)
    total = sum(counts.values())

    distribution: dict[str, float] = {}
    for emo in EMOTION_LABELS:
        c = counts.get(emo.lower(), 0)
        distribution[emo] = float(round((c / total * 100.0), 2)) if total > 0 else 0.0
    return distribution


def detect_negative_streak(
    db_or_logs: Any,
    employee_id: str,
    streak_days: int = 3,
    reference_date: date | None = None,
) -> tuple[bool, int]:
    """Detect if an employee has had negative Mood Index for streak_days consecutive active days.

    Returns:
        (has_alert, streak_count)
    """
    trends = get_daily_mood_trends(
        db_or_logs, employee_id=employee_id, days=streak_days * 3, reference_date=reference_date
    )
    # Consider only days that had actual emotion logs recorded
    active_days = [t for t in trends if t["total_logs"] > 0]
    if len(active_days) < streak_days:
        return False, 0

    # Inspect trailing active days backwards from the most recent
    streak = 0
    for day_record in reversed(active_days):
        if day_record["mood_index"] < 0.0:
            streak += 1
        else:
            break

    return streak >= streak_days, streak
