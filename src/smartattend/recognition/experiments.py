"""Append one row to results/tables/experiments.csv (columns fixed by docs/03, section 7).

Every training run is logged there, including failed ones. train.py and
evaluate.py both use this helper so the columns never drift apart.
"""

from __future__ import annotations

import csv
from pathlib import Path

FIELDS = [
    "date", "member", "module", "run_name", "backbone", "loss", "lr", "batch_size",
    "epochs", "optimizer", "augmentation", "metric_name", "metric_value",
    "weights_file", "notes",
]


def append_experiment(csv_path: str | Path, row: dict) -> None:
    """Append `row` (keys must be in FIELDS; missing keys are left empty)."""
    unknown = set(row) - set(FIELDS)
    if unknown:
        raise ValueError(f"Unknown experiments.csv columns: {sorted(unknown)}")

    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    # A file saved without a final newline would glue our row onto its last line.
    needs_newline = False
    if not needs_header:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            needs_newline = f.read(1) not in (b"\n", b"\r")

    with open(path, "a", newline="", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if needs_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDS})