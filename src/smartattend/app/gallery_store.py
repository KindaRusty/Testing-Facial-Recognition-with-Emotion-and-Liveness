"""Keep registrations across app restarts (the gallery itself lives only in memory).

Each registration is saved with Hung's FaceDatabase (`employees` + `embeddings` tables in the
shared app_data/smartattend.db) and reloaded into the InMemoryGallery at start-up. Matching still
uses the gallery's rule (top_k samples, min_margin), so loading changes nothing about recognition.

Embeddings only make sense for the model that produced them: a person registered with
triplet_v2 cannot be matched by triplet_v4. Every saved person is therefore tagged with the
recognition model (`employee_models` table), and only people registered with the model in use
are loaded; the others are reported in a warning and replaced if they register again.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path

import numpy as np

from smartattend.recognition.face_db import FaceDatabase

from .gallery import InMemoryGallery

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS employee_models (
    employee_code TEXT PRIMARY KEY,
    model_tag     TEXT NOT NULL
);
"""


def model_tag(weights: str | Path, embedder: object) -> str:
    """Identify the recognition model: weights file name + size, or 'dummy' for the dummy embedder."""
    if type(embedder).__name__ == "DummyEmbedder":
        return "dummy"
    path = Path(weights)
    size = path.stat().st_size if path.is_file() else 0
    return f"{path.name}:{size}"


class GalleryStore:
    def __init__(self, db_path: str | Path, tag: str, metric: str = "cosine", threshold: float = 0.45):
        self.tag = tag
        self.face_db = FaceDatabase(db_path, metric=metric, threshold=threshold)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)

    def _tags(self) -> dict[str, str]:
        with self._lock:
            return dict(self._conn.execute("SELECT employee_code, model_tag FROM employee_models").fetchall())

    def load_into(self, gallery: InMemoryGallery) -> str | None:
        """Enroll every saved person of this model into `gallery`; return a warning about the others."""
        tags = self._tags()
        loaded, skipped = [], []
        for code, name, samples in self.face_db.samples():
            if tags.get(code) != self.tag:
                skipped.append(code)
                continue
            if code not in gallery:
                gallery.enroll(code, name, list(samples))
                loaded.append(code)
        logger.info("Loaded %d registered people from the database (%s)", len(loaded), self.tag)
        if skipped:
            return (f"{len(skipped)} saved registration(s) were made with another recognition model and are "
                    f"not loaded ({', '.join(skipped)}): register them again")
        return None

    def save(self, code: str, name: str, embeddings: list[np.ndarray]) -> None:
        """Store one registration (replaces a saved person with the same code, e.g. from an old model)."""
        if code in {c for c, _ in self.face_db.list_employees()}:
            self.face_db.delete(code)
        self.face_db.enroll(code, name, embeddings)
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO employee_models (employee_code, model_tag) VALUES (?, ?)",
                               (code, self.tag))

    def close(self) -> None:
        self.face_db.close()
        with self._lock:
            self._conn.close()
