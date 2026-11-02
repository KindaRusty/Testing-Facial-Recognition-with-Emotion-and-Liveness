"""Webcam threshold calibration (issue #22): same-person vs other-person scores -> a threshold.

scripts/calibrate_threshold.py records, for every frame of a known person in front of the
demo webcam, the similarity to every registered template. summarise() splits those rows
into genuine (same person) and impostor (someone else) scores and suggests a threshold.

Scores are similarity_score values: higher = more similar, euclidean is -distance.
to_config_threshold() converts back to the number that goes into config.yaml.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIELDS = ("timestamp", "person", "candidate", "score", "metric", "model_tag")


@dataclass(frozen=True)
class Summary:
    metric: str
    genuine: np.ndarray  # scores of a person against their own template
    impostor: np.ndarray  # scores of a person against everyone else's template
    separable: bool  # every genuine score is above every impostor score
    suggested: float  # similarity-scale threshold
    genuine_accept_rate: float  # share of genuine frames accepted at `suggested`
    impostor_accept_rate: float  # share of impostor frames accepted at `suggested`

    @property
    def config_threshold(self) -> float:
        return to_config_threshold(self.suggested, self.metric)


def to_config_threshold(score: float, metric: str) -> float:
    """config.yaml stores a cosine similarity, or a euclidean *distance* (= -score)."""
    return score if metric == "cosine" else -score


def summarise(rows: list[dict], max_impostor_rate: float = 0.01) -> Summary:
    """Suggest a threshold from recorded rows (dicts with the FIELDS keys).

    Separable scores: the midpoint between the highest impostor and the lowest genuine score.
    Overlapping scores: the lowest threshold that accepts at most `max_impostor_rate` of the
    impostor frames, so the trade-off is visible in the genuine accept rate.
    """
    metrics = {r["metric"] for r in rows}
    if len(metrics) != 1:
        raise ValueError(f"rows must use one metric, got {sorted(metrics) or 'none'}")
    genuine = np.array([float(r["score"]) for r in rows if r["person"] == r["candidate"]])
    impostor = np.array([float(r["score"]) for r in rows if r["person"] != r["candidate"]])
    if genuine.size == 0 or impostor.size == 0:
        raise ValueError(
            "need both same-person and other-person scores: register at least 2 people, "
            "then record each of them with --person"
        )

    separable = bool(genuine.min() > impostor.max())
    if separable:
        suggested = float((genuine.min() + impostor.max()) / 2)
    else:
        # Sorted impostor scores: accepting score >= s lets through the ones at or above s
        ranked = np.sort(impostor)
        allowed = int(np.floor(max_impostor_rate * ranked.size))
        suggested = float(np.nextafter(ranked[ranked.size - allowed - 1], np.inf))
    return Summary(
        metric=metrics.pop(),
        genuine=genuine,
        impostor=impostor,
        separable=separable,
        suggested=suggested,
        genuine_accept_rate=float(np.mean(genuine >= suggested)),
        impostor_accept_rate=float(np.mean(impostor >= suggested)),
    )


def read_rows(path: str | Path, model_tag: str | None = None) -> list[dict]:
    """Rows of the score CSV, keeping only `model_tag` (default: the tag of the newest row)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    tag = rows[-1]["model_tag"] if model_tag is None else model_tag
    return [r for r in rows if r["model_tag"] == tag]


def append_rows(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
