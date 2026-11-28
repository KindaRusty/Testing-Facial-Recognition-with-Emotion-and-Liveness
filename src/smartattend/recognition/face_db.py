"""Face database: enroll, identify, duplicate check (Member 1).

Shares one SQLite file with the attendance tables (Member 4); this module only
touches `employees` and `embeddings`. Only embeddings are stored, never face
images (privacy note for the report).

Matching uses smartattend.common.metrics.similarity_score, the same function the
ROC evaluation uses, so a threshold chosen from recognition_auc.csv works here.
`threshold` is in the natural unit of the metric, exactly as written in
recognition_auc.csv: a cosine similarity (accept if >= threshold) or a euclidean
distance (accept if <= threshold). Scores returned by identify() are always
"higher = more similar" (euclidean is a negative distance).

Adaptive template (issue #16, scenario B): update_template() blends a confident, live
login into the stored template, so the template follows slow appearance changes.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import numpy as np

from smartattend.common.interfaces import EMBEDDING_DIM
from smartattend.common.metrics import l2_normalize, similarity_score

# Adaptive template (#16 B): template <- normalize(ALPHA * template + (1 - ALPHA) * new_embedding),
# applied only when score >= threshold + UPDATE_MARGIN and liveness is REAL.
TEMPLATE_ALPHA = 0.9
UPDATE_MARGIN = 0.1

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
    is_template INTEGER NOT NULL DEFAULT 0    -- 1 = averaged template used for matching
);
CREATE INDEX IF NOT EXISTS idx_embeddings_employee ON embeddings(employee_id);
"""


class FaceDatabase:
    def __init__(self, db_path: str | Path, metric: str = "cosine", threshold: float | None = None):
        # Same signature as the plan (docs/members/TV1_..., section 3.5). Without an explicit
        # threshold the value is read from configs/config.yaml (recognition.threshold, chosen
        # from recognition_auc.csv) instead of being hard-coded here.
        if threshold is None:
            from smartattend.common.config import load_config

            threshold = load_config()["recognition"]["threshold"]
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"Unknown metric: {metric!r}")
        self.metric = metric
        self.threshold = threshold
        # Lowest accepted score on the "higher = more similar" scale.
        self._min_score = threshold if metric == "cosine" else -threshold
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # The GUI and the model thread may both use the database, so guard it with a lock.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        self._codes: list[str] = []
        self._templates = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        self._reload()

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> "FaceDatabase":
        """Build the shared database from configs/config.yaml (paths.database, recognition.*)."""
        from smartattend.common.config import load_config, resolve

        cfg = cfg or load_config()
        rec = cfg["recognition"]
        return cls(resolve(cfg["paths"]["database"]), threshold=rec["threshold"], metric=rec["metric"])

    # ------------------------------------------------------------------ #
    def _reload(self) -> None:
        """Cache every template in memory so identify() is one matrix operation."""
        rows = self._conn.execute(
            "SELECT e.employee_code, m.vector FROM embeddings m "
            "JOIN employees e ON e.id = m.employee_id WHERE m.is_template = 1 ORDER BY e.id"
        ).fetchall()
        self._codes = [code for code, _ in rows]
        if rows:
            self._templates = np.stack([np.frombuffer(blob, dtype=np.float32) for _, blob in rows])
        else:
            self._templates = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    @staticmethod
    def _stack(embeddings: list[np.ndarray]) -> np.ndarray:
        if not embeddings:
            raise ValueError("At least one embedding is required")
        arr = np.stack([np.asarray(e, dtype=np.float32).reshape(-1) for e in embeddings])
        if arr.shape[1] != EMBEDDING_DIM:
            raise ValueError(f"Embeddings must have {EMBEDDING_DIM} values, got {arr.shape[1]}")
        return l2_normalize(arr).astype(np.float32)

    @staticmethod
    def _template(samples: np.ndarray) -> np.ndarray:
        """Re-normalised mean of the samples: averaging several shots reduces noise."""
        return l2_normalize(samples.mean(axis=0)).astype(np.float32)

    # ------------------------------------------------------------------ #
    def enroll(self, employee_code: str, name: str, embeddings: list[np.ndarray]) -> int:
        """Store all samples plus their re-normalised mean as the matching template.

        Returns the new employee id. Raises ValueError if the code already exists.
        """
        samples = self._stack(embeddings)
        template = self._template(samples)
        with self._lock:
            try:
                # `with self._conn` commits on success and rolls everything back on error,
                # so a failed enroll never leaves a half-written employee behind.
                with self._conn:
                    cur = self._conn.execute(
                        "INSERT INTO employees (employee_code, name) VALUES (?, ?)", (employee_code, name)
                    )
                    employee_id = cur.lastrowid
                    self._conn.executemany(
                        "INSERT INTO embeddings (employee_id, vector, is_template) VALUES (?, ?, 0)",
                        [(employee_id, s.tobytes()) for s in samples],
                    )
                    self._conn.execute(
                        "INSERT INTO embeddings (employee_id, vector, is_template) VALUES (?, ?, 1)",
                        (employee_id, template.tobytes()),
                    )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Employee code {employee_code!r} is already enrolled") from exc
            self._reload()
        return employee_id

    def identify(self, embedding: np.ndarray) -> tuple[str | None, float]:
        """Return (employee_code, score) of the best match, or (None, score) below the threshold.

        score is "higher = more similar" (negative distance for euclidean). With an
        empty database the result is (None, -inf).
        """
        emb = self._stack([embedding])[0]
        with self._lock:
            if not self._codes:
                return None, float("-inf")
            scores = similarity_score(self._templates, emb[None, :], self.metric)
            best = int(np.argmax(scores))
            score = float(scores[best])
            return (self._codes[best] if score >= self._min_score else None), score

    def find_duplicate(self, embeddings: list[np.ndarray]) -> str | None:
        """Return the code of an existing employee that already matches these samples, if any."""
        template = self._template(self._stack(embeddings))
        code, _ = self.identify(template)
        return code

    def update_template(
        self,
        employee_code: str,
        embedding: np.ndarray,
        is_real: bool,
        alpha: float = TEMPLATE_ALPHA,
        margin: float = UPDATE_MARGIN,
    ) -> bool:
        """Blend a new login embedding into the employee's template (adaptive template, #16 B).

        Updates only when liveness is REAL and the score is at least threshold + margin on the
        "higher = more similar" scale, so a spoof or a borderline match never changes the
        template. Returns True if the template was updated.
        """
        if not is_real:
            return False
        emb = self._stack([embedding])[0]
        with self._lock:
            if employee_code not in self._codes:
                return False
            idx = self._codes.index(employee_code)
            old = self._templates[idx]
            score = float(similarity_score(old[None, :], emb[None, :], self.metric)[0])
            if score < self._min_score + margin:
                return False
            new = l2_normalize(alpha * old + (1.0 - alpha) * emb).astype(np.float32)
            with self._conn:
                self._conn.execute(
                    "UPDATE embeddings SET vector = ? WHERE is_template = 1 AND employee_id = "
                    "(SELECT id FROM employees WHERE employee_code = ?)",
                    (new.tobytes(), employee_code),
                )
            self._reload()
            return True

    # ------------------------------------------------------------------ #
    def delete(self, employee_code: str) -> bool:
        """Remove an employee and their embeddings. Returns True if someone was removed."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM employees WHERE employee_code = ?", (employee_code,))
            self._conn.commit()
            self._reload()
            return cur.rowcount > 0

    def samples(self) -> list[tuple[str, str, np.ndarray]]:
        """(employee_code, name, (n_samples, EMBEDDING_DIM) registration samples) of everyone enrolled.

        The app reloads these into its gallery at start-up, so registrations survive a restart.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT e.employee_code, e.name, m.vector FROM embeddings m "
                "JOIN employees e ON e.id = m.employee_id WHERE m.is_template = 0 ORDER BY e.id, m.id"
            ).fetchall()
        people: dict[str, tuple[str, list[np.ndarray]]] = {}
        for code, name, blob in rows:
            people.setdefault(code, (name, []))[1].append(np.frombuffer(blob, dtype=np.float32))
        return [(code, name, np.stack(vectors)) for code, (name, vectors) in people.items()]

    def list_employees(self) -> list[tuple[str, str]]:
        """(employee_code, name) of everyone enrolled."""
        with self._lock:
            return self._conn.execute("SELECT employee_code, name FROM employees ORDER BY id").fetchall()

    def close(self) -> None:
        with self._lock:
            self._conn.close()