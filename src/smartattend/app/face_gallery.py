"""Registered faces, stored in SQLite so registrations survive an app restart.

Stand-in for Hung's FaceDatabase (issue #20, TV1 plan section 3.5) with the same
`employees` / `embeddings` tables in app_data/smartattend.db, plus one extra column,
`embeddings.model_tag`: a template only means something to the recognition model that
produced it (dummy vs real, or older weights), so templates from another model are not
loaded and the window asks to register those people again.

All templates of the current model are kept in RAM, so identify() is one matrix product.
The app calls match() from the video thread and enroll() / find_duplicate() / `in` from
the GUI thread, so every method takes the same lock.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from smartattend.common.metrics import l2_normalize, similarity_score

SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_code TEXT UNIQUE NOT NULL,
    name          TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL REFERENCES employees(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,                -- np.float32(512).tobytes()
    is_template INTEGER NOT NULL DEFAULT 0,   -- 1 = averaged template used for matching
    model_tag   TEXT NOT NULL DEFAULT ''      -- recognition model that produced the vector
);
"""


@dataclass(frozen=True)
class Match:
    """Result of comparing one face with every registered person."""

    employee_id: str | None  # accepted match; None = Unknown
    name: str | None
    score: float | None  # similarity to the closest person (higher = more similar); None if nobody is registered
    closest_id: str | None  # closest person even when rejected, so the threshold can be tuned on screen
    closest_name: str | None
    margin: float | None  # best score - second best score; None with fewer than 2 people


@dataclass(frozen=True)
class Registration:
    """One row of `list_registrations()`, for scripts/manage_faces.py."""

    employee_id: str
    name: str
    created_at: str
    model_tags: tuple[str, ...]
    n_samples: int


class FaceGallery:
    def __init__(
        self,
        path: str | Path = ":memory:",
        metric: str = "cosine",
        threshold: float = 0.45,
        min_margin: float = 0.0,
        model_tag: str = "",
    ):
        self.metric = metric
        self.threshold = threshold
        # similarity_score is "higher = more similar" for both metrics (euclidean -> -distance),
        # so a distance threshold from the ROC curve is negated to compare the same way
        self.min_score = threshold if metric == "cosine" else -threshold
        # With 2+ people the winner must beat the runner-up by this much; a face that sits
        # between two templates is Unknown rather than a coin flip
        self.min_margin = min_margin
        self.model_tag = model_tag
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(embeddings)")}
            if "model_tag" not in columns:  # tables created by FaceDatabase before this column existed
                self._conn.execute("ALTER TABLE embeddings ADD COLUMN model_tag TEXT NOT NULL DEFAULT ''")
        self._load()

    # ---- loading ------------------------------------------------------------------------

    def _load(self) -> None:
        with self._lock:
            rows = self._conn.execute(
                "SELECT e.employee_code, e.name, x.vector FROM embeddings x JOIN employees e ON e.id = x.employee_id"
                " WHERE x.is_template = 1 AND x.model_tag = ? ORDER BY e.id",
                (self.model_tag,),
            ).fetchall()
            self._ids = [code for code, _, _ in rows]
            self._names = [name for _, name, _ in rows]
            self._matrix = _stack([np.frombuffer(blob, dtype=np.float32) for _, _, blob in rows])
            self._stale = [
                code for (code,) in self._conn.execute(
                    "SELECT employee_code FROM employees e WHERE NOT EXISTS (SELECT 1 FROM embeddings x"
                    " WHERE x.employee_id = e.id AND x.is_template = 1 AND x.model_tag = ?) ORDER BY e.id",
                    (self.model_tag,),
                )
            ]

    @property
    def warnings(self) -> list[str]:
        """Shown in the window: people whose templates belong to another recognition model."""
        with self._lock:
            if not self._stale:
                return []
            return [
                f"Recognition: {len(self._stale)} registered people ({', '.join(self._stale)}) were enrolled "
                "with another recognition model - register them again or remove them with "
                "scripts/manage_faces.py delete-stale"
            ]

    # ---- queries used by the app --------------------------------------------------------

    def __len__(self) -> int:
        with self._lock:
            return len(self._ids)

    def __contains__(self, employee_id: object) -> bool:
        with self._lock:
            return employee_id in self._ids

    def name_of(self, employee_id: str) -> str | None:
        with self._lock:
            return self._names[self._ids.index(employee_id)] if employee_id in self._ids else None

    def scores(self, embedding: np.ndarray) -> dict[str, float]:
        """Similarity to every registered person (scripts/calibrate_threshold.py)."""
        with self._lock:
            if not self._ids:
                return {}
            values = similarity_score(self._matrix, embedding[None, :], self.metric)
            return dict(zip(self._ids, map(float, values)))

    def match(self, embedding: np.ndarray) -> Match:
        with self._lock:
            if not self._ids:
                return Match(None, None, None, None, None, None)
            values = similarity_score(self._matrix, embedding[None, :], self.metric)
            order = np.argsort(values)[::-1]
            best = int(order[0])
            score = float(values[best])
            margin = float(values[best] - values[order[1]]) if len(order) > 1 else None
            accepted = score >= self.min_score and (margin is None or margin >= self.min_margin)
            closest_id, closest_name = self._ids[best], self._names[best]
        if not accepted:
            return Match(None, None, score, closest_id, closest_name, margin)
        return Match(closest_id, closest_name, score, closest_id, closest_name, margin)

    def identify(self, embedding: np.ndarray) -> tuple[str | None, str | None, float | None]:
        """Return (employee_id, name, score) of the accepted match, or (None, None, score) when Unknown."""
        m = self.match(embedding)
        return m.employee_id, m.name, m.score

    def find_duplicate(self, embeddings: list[np.ndarray]) -> str | None:
        """Return the ID of an already registered person who matches these samples, if any.

        Uses the same mean template and threshold as enroll()/identify(), so "duplicate"
        means "the app would already recognise this person as X". The margin rule is not
        applied: two close candidates still mean "possibly already registered".
        """
        if not embeddings:
            return None
        m = self.match(_template(embeddings))
        return m.closest_id if m.score is not None and m.score >= self.min_score else None

    # ---- changes ------------------------------------------------------------------------

    def enroll(self, employee_id: str, name: str, embeddings: list[np.ndarray]) -> None:
        """Store every sample plus their re-normalised mean as the person's matching template.

        An ID registered only with another recognition model can be registered again:
        its old samples are replaced, since the current model cannot use them.
        """
        if not embeddings:
            raise ValueError("enroll() needs at least one embedding")
        samples = [np.asarray(e, dtype=np.float32) for e in embeddings]
        template = _template(samples)
        with self._lock:
            if employee_id in self._ids:
                raise ValueError(f"Employee ID {employee_id!r} is already registered")
            with self._conn:
                row = self._conn.execute("SELECT id FROM employees WHERE employee_code = ?", (employee_id,)).fetchone()
                if row is None:
                    pk = self._conn.execute(
                        "INSERT INTO employees (employee_code, name) VALUES (?, ?)", (employee_id, name)
                    ).lastrowid
                else:
                    pk = row[0]
                    self._conn.execute("UPDATE employees SET name = ? WHERE id = ?", (name, pk))
                    self._conn.execute("DELETE FROM embeddings WHERE employee_id = ?", (pk,))
                self._conn.executemany(
                    "INSERT INTO embeddings (employee_id, vector, is_template, model_tag) VALUES (?, ?, ?, ?)",
                    [(pk, s.tobytes(), 0, self.model_tag) for s in samples]
                    + [(pk, template.tobytes(), 1, self.model_tag)],
                )
            self._ids.append(employee_id)
            self._names.append(name)
            self._matrix = _stack([*self._matrix, template])
            if employee_id in self._stale:
                self._stale.remove(employee_id)

    def delete(self, employee_id: str) -> bool:
        """Remove a person and all their samples. Returns False if the ID is unknown."""
        with self._lock, self._conn:
            # Delete the samples explicitly: ON DELETE CASCADE needs PRAGMA foreign_keys on every connection
            self._conn.execute(
                "DELETE FROM embeddings WHERE employee_id IN (SELECT id FROM employees WHERE employee_code = ?)",
                (employee_id,),
            )
            deleted = self._conn.execute("DELETE FROM employees WHERE employee_code = ?", (employee_id,)).rowcount
        self._load()
        return deleted > 0

    def delete_stale(self) -> list[str]:
        """Remove everyone who has no template from the current model. Returns their IDs."""
        with self._lock:
            stale = list(self._stale)
        for employee_id in stale:
            self.delete(employee_id)
        return stale

    def list_registrations(self) -> list[Registration]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT e.employee_code, e.name, e.created_at,"
                " COALESCE(GROUP_CONCAT(DISTINCT x.model_tag), ''),"
                " COALESCE(SUM(CASE WHEN x.is_template = 0 THEN 1 ELSE 0 END), 0)"
                " FROM employees e LEFT JOIN embeddings x ON x.employee_id = e.id GROUP BY e.id ORDER BY e.id"
            ).fetchall()
        return [
            Registration(code, name, created, tuple(t for t in tags.split(",") if t), int(n))
            for code, name, created, tags, n in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _template(embeddings: list[np.ndarray]) -> np.ndarray:
    """Re-normalised mean of the samples: the vector stored and compared for one person."""
    return l2_normalize(np.mean(np.stack(embeddings), axis=0)).astype(np.float32)


def _stack(vectors: list[np.ndarray]) -> np.ndarray:
    return np.stack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
