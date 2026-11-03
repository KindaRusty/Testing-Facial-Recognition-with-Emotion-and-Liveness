"""In-memory face gallery: stand-in for Hung's FaceDatabase (issue #20), same enroll/identify idea, no SQLite.

Every registration sample is kept (no averaging): a person's score is the mean of their `top_k`
best sample scores, so one frontal sample is not blurred by the head-turn samples. A match also
needs a `min_margin` lead over the second-best person, so a face cannot flip between two
look-alike employees. The video thread calls identify() while the GUI thread enrolls, hence the lock.
"""

from __future__ import annotations

import threading

import numpy as np

from smartattend.common.metrics import l2_normalize, similarity_score


class InMemoryGallery:
    def __init__(self, metric: str = "cosine", threshold: float = 0.45, top_k: int = 1, min_margin: float = 0.0):
        self.metric = metric
        # similarity_score is "higher = more similar" for both metrics (euclidean -> -distance),
        # so a distance threshold from the ROC curve is negated to compare the same way
        self.min_score = threshold if metric == "cosine" else -threshold
        self.top_k = max(1, int(top_k))
        self.min_margin = float(min_margin)
        self._people: dict[str, tuple[str, np.ndarray]] = {}  # employee_id -> (name, (n_samples, dim))
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._people)

    def __contains__(self, employee_id: object) -> bool:
        return employee_id in self._people

    def name_of(self, employee_id: str) -> str | None:
        person = self._people.get(employee_id)
        return person[0] if person else None

    def enroll(self, employee_id: str, name: str, embeddings: list[np.ndarray]) -> None:
        """Store every registration embedding (L2-normalised) for this person."""
        if not embeddings:
            raise ValueError("enroll() needs at least one embedding")
        with self._lock:
            if employee_id in self._people:
                raise ValueError(f"Employee ID {employee_id!r} is already registered")
            self._people[employee_id] = (name, l2_normalize(np.stack(embeddings)).astype(np.float32))

    def _score(self, samples: np.ndarray, embedding: np.ndarray) -> float:
        """One person's score: mean of their top_k sample scores."""
        scores = np.sort(similarity_score(samples, embedding[None, :], self.metric))[::-1]
        return float(scores[: self.top_k].mean())

    def score_of(self, employee_id: str, embedding: np.ndarray) -> float | None:
        person = self._people.get(employee_id)
        return self._score(person[1], embedding) if person else None

    def rank(self, embedding: np.ndarray) -> list[tuple[float, str, str]]:
        """(score, employee_id, name) of every person, best first."""
        with self._lock:
            return sorted(((self._score(s, embedding), pid, name) for pid, (name, s) in self._people.items()),
                          reverse=True)

    def identify(self, embedding: np.ndarray) -> tuple[str | None, str | None, float | None]:
        """(employee_id, name, score) of the best person, or (None, None, score) if rejected."""
        return self.decide(self.rank(embedding))

    def decide(self, ranked: list[tuple[float, str, str]]) -> tuple[str | None, str | None, float | None]:
        """Accept the top of a rank() list, unless its score is below the threshold or the
        second-best person is closer than `min_margin` (ambiguous between two people)."""
        if not ranked:
            return None, None, None
        score, employee_id, name = ranked[0]
        if score < self.min_score or (len(ranked) > 1 and score - ranked[1][0] < self.min_margin):
            return None, None, score
        return employee_id, name, score

    def find_duplicate(self, embeddings: list[np.ndarray]) -> str | None:
        """ID of a registered person the new samples' mean already matches ("would be recognised as X")."""
        if not embeddings:
            return None
        return self.identify(l2_normalize(np.mean(np.stack(embeddings), axis=0)))[0]
