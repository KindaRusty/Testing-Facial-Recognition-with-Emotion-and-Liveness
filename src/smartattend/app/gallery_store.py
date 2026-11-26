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

import hashlib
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
    """Identify the recognition model: 'name:size:sha1', or 'dummy' for the dummy embedder.

    Name + size alone is not enough: two trainings of the same architecture give files of the same
    size (weights/recognition/Hung/softmax_best.pth and Kien/softmax_best.pth are both 45,849,306 bytes),
    so a retrained file saved under the old name would silently reuse embeddings of the old model.
    The content hash (about 0.1 s for a 45 MB file, once at start-up) tells them apart.
    """
    if type(embedder).__name__ == "DummyEmbedder":
        return "dummy"
    path = Path(weights)
    if not path.is_file():
        return f"{path.name}:0"
    digest = hashlib.sha1()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return f"{path.name}:{path.stat().st_size}:{digest.hexdigest()[:12]}"


def legacy_tag(tag: str) -> str | None:
    """The 'name:size' tag that older versions saved for the same weights, or None."""
    parts = tag.split(":")
    return ":".join(parts[:2]) if len(parts) == 3 else None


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
        old_tag = legacy_tag(self.tag)
        loaded, skipped, upgraded = [], [], []
        for code, name, samples in self.face_db.samples():
            if old_tag is not None and tags.get(code) == old_tag:
                # Saved by an older version (name + size only): assume these weights, tag them with the hash
                upgraded.append(code)
            elif tags.get(code) != self.tag:
                skipped.append(code)
                continue
            if code not in gallery:
                gallery.enroll(code, name, list(samples))
                loaded.append(code)
        if upgraded:
            with self._lock, self._conn:
                self._conn.executemany("UPDATE employee_models SET model_tag = ? WHERE employee_code = ?",
                                       [(self.tag, code) for code in upgraded])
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
