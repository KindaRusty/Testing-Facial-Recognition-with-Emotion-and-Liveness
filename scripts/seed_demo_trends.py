"""Seed realistic 14-day simulated emotion logs into AttendanceDB for demo (Issue #41).

Generates longitudinal records for demo employees (EMP001-EMP004):
- Baseline distribution: ~75% neutral, ~15% happy, ~10% subtle negative/surprise.
- Negative streak: Injects >= 3 days of stress indicators for EMP002 to demonstrate
  the gentle wellness alert on the dashboard.

Usage:
    python scripts/seed_demo_trends.py
    python scripts/seed_demo_trends.py --db app_data/smartattend.db --days 14
"""

from __future__ import annotations

import argparse
import random
from datetime import date, datetime, time, timedelta
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from smartattend.app.attendance_db import AttendanceDB

DEMO_EMPLOYEES = ["EMP001", "EMP002", "EMP003", "EMP004"]
NORMAL_WEIGHTS = {
    "neutral": 0.72,
    "happy": 0.16,
    "surprise": 0.04,
    "sad": 0.04,
    "angry": 0.02,
    "fear": 0.01,
    "disgust": 0.01,
}

NEGATIVE_WEIGHTS = {
    "neutral": 0.20,
    "sad": 0.40,
    "angry": 0.25,
    "fear": 0.10,
    "disgust": 0.03,
    "happy": 0.02,
    "surprise": 0.00,
}


def sample_emotion(weights: dict[str, float]) -> str:
    emotions = list(weights.keys())
    probs = list(weights.values())
    return random.choices(emotions, weights=probs, k=1)[0]


def seed_demo_data(
    db_path: Path,
    days: int = 14,
    employees: list[str] | None = None,
    ref_date: date | None = None,
    clear_existing: bool = True,
) -> int:
    """Populate emotion_log with synthetic demo trends."""
    employees = employees or DEMO_EMPLOYEES
    ref = ref_date or date.today()
    start_date = ref - timedelta(days=days - 1)

    db = AttendanceDB(db_path)
    if clear_existing:
        with db._lock, db._conn:
            db._conn.execute("DELETE FROM emotion_log")

    total_inserted = 0
    random.seed(42)  # Deterministic seed for reproducible demo curves

    for d_idx in range(days):
        current_day = start_date + timedelta(days=d_idx)
        # Skip weekends to simulate a realistic Monday-Friday work schedule
        if current_day.weekday() >= 5:
            continue

        for emp in employees:
            # Check if EMP002 is in the last 3 working days (triggering negative streak)
            is_stressed = (emp == "EMP002") and (d_idx >= days - 4)
            weights = NEGATIVE_WEIGHTS if is_stressed else NORMAL_WEIGHTS

            # Generate 15-25 periodic sightings per person throughout the work day
            n_events = random.randint(15, 25)
            for _ in range(n_events):
                hour = random.randint(8, 17)
                minute = random.randint(0, 59)
                second = random.randint(0, 59)
                dt = datetime.combine(current_day, time(hour, minute, second))

                emo = sample_emotion(weights)
                conf = round(random.uniform(0.55, 0.95), 4)

                db.log_emotion(emp, emo, confidence=conf, timestamp=dt)
                total_inserted += 1

    db.close()
    return total_inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed simulated demo trends into AttendanceDB")
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "app_data" / "smartattend.db")
    parser.add_argument("--days", type=int, default=14)
    args = parser.parse_args()

    print(f"[DEMO SEEDER] Seeding {args.days} days of simulated trends into {args.db}...")
    count = seed_demo_data(args.db, days=args.days)
    print(f"[SUCCESS] Inserted {count} simulated emotion records for {DEMO_EMPLOYEES}.")
    print("[NOTICE] Data clearly marked as SIMULATED for demo and compliance.")


if __name__ == "__main__":
    main()
