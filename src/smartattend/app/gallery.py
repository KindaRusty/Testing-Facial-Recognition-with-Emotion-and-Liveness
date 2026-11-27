"""In-memory face gallery: stand-in for Hung's FaceDatabase (issue #20), same enroll/identify idea, no SQLite.

Every registration sample is kept (no averaging): a person's score is the mean of their `top_k`
best sample scores, so one frontal sample is not blurred by the head-turn samples. A match also
needs a `min_margin` lead over the second-best person, so a face cannot flip between two
look-alike employees. The video thread calls identify() while the GUI thread enrolls, hence the lock.

Adaptive template (issue #16 B): adapt() keeps one extra, slowly updated sample per person that
follows appearance changes (hat, glasses, lighting). It is just one more sample for the top_k score.
"""

from __future__ import annotations

import threading

import numpy as np

from smartattend.common.metrics import l2_normalize, similarity_score

# Adaptive template (#16 B): template <- normalize(ALPHA * template + (1 - ALPHA) * new_embedding),
# only when the face is identified as that person with score >= threshold + MARGIN.
ADAPT_ALPHA = 0.9
ADAPT_MARGIN = 0.1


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
        self._adapted: set[str] = set()  # people whose LAST sample row is the adaptive template
        # rank() scores everyone with one matrix product instead of one call per person (8 samples each,
        # per face per frame): 5 people 115 -> 18 us, 50 people 1.2 ms -> 39 us, 200 people 5-15 ms -> 0.18 ms.
        # (ids, names, samples padded to (people * max_samples, dim), valid (people, max_samples));
        # rebuilt lazily after enroll() / adapt(), always under the lock
        self._matrix: tuple[list[str], list[str], np.ndarray, np.ndarray] | None = None

    @property
    def threshold(self) -> float:
        """recognition.threshold as written in config.yaml (a distance for euclidean)."""
        return self.min_score if self.metric == "cosine" else -self.min_score

    def set_threshold(self, threshold: float) -> None:
        """Change the threshold while the app runs (Settings dialog); takes effect on the next frame."""
        self.min_score = float(threshold) if self.metric == "cosine" else -float(threshold)

    def __len__(self) -> int:
        return len(self._people)

    def __contains__(self, employee_id: object) -> bool:
        return employee_id in self._people

    def employees(self) -> dict[str, str]:
        """employee_id -> name of everyone registered (for the attendance report, #53)."""
        with self._lock:
            return {employee_id: name for employee_id, (name, _) in self._people.items()}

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
            self._matrix = None

    def _score(self, samples: np.ndarray, embedding: np.ndarray) -> float:
        """One person's score: mean of their top_k sample scores."""
        scores = np.sort(similarity_score(samples, embedding[None, :], self.metric))[::-1]
        return float(scores[: self.top_k].mean())

    def score_of(self, employee_id: str, embedding: np.ndarray) -> float | None:
        person = self._people.get(employee_id)
        return self._score(person[1], embedding) if person else None

    def _all_samples(self) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
        """Every person's samples in one padded matrix (call with the lock held)."""
        if self._matrix is None:
            people = list(self._people.items())
            rows = max(len(samples) for _, (_, samples) in people)
            padded = np.zeros((len(people), rows, people[0][1][1].shape[1]), dtype=np.float32)
            valid = np.zeros((len(people), rows), dtype=bool)
            for i, (_, (_, samples)) in enumerate(people):
                padded[i, : len(samples)] = samples
                valid[i, : len(samples)] = True
            self._matrix = ([pid for pid, _ in people], [name for _, (name, _) in people],
                            padded.reshape(-1, padded.shape[2]), valid)
        return self._matrix

    def rank(self, embedding: np.ndarray) -> list[tuple[float, str, str]]:
        """(score, employee_id, name) of every person, best first: the scores of _score() per person
        (same order, scores within float32 rounding; tests/test_gallery_rank.py)."""
        with self._lock:
            if not self._people:
                return []
            ids, names, samples, valid = self._all_samples()
            if self.metric == "cosine":  # samples are L2-normalised by enroll()/adapt(): a dot product is the cosine
                scores = samples @ l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
            else:
                scores = similarity_score(samples, embedding[None, :], self.metric)
            scores = scores.reshape(valid.shape)
            k = min(self.top_k, valid.shape[1])
            best = -np.sort(-np.where(valid, scores, -np.inf), axis=1)[:, :k]  # each person's k best, padding last
            used = np.minimum(valid.sum(axis=1), k).astype(np.float32)  # fewer samples than top_k: mean of all
            person = np.where(np.isfinite(best), best, 0).sum(axis=1, dtype=np.float32) / used
            return sorted(zip(person.tolist(), ids, names), reverse=True)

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

    def adapt(self, employee_id: str, embedding: np.ndarray, alpha: float = ADAPT_ALPHA,
              margin: float = ADAPT_MARGIN) -> bool:
        """Blend a confident login into this person's adaptive template (issue #16 B).

        Call only for a REAL face (the pipeline never reaches here for SPOOF). Updates only if the face
        is identified as `employee_id` by the normal rule (threshold + min_margin) with a score of at
        least threshold + margin. The first update adds one extra sample (the mean of the registration
        samples, blended); later updates move that same sample. Returns True if it was updated.
        """
        emb = l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
        winner, _, score = self.identify(emb)
        if winner != employee_id or score is None or score < self.min_score + margin:
            return False
        with self._lock:
            person = self._people.get(employee_id)
            if person is None:
                return False
            name, samples = person
            if employee_id in self._adapted:
                template, samples = samples[-1], samples[:-1]
            else:
                template = l2_normalize(samples.mean(axis=0))
            template = l2_normalize(alpha * template + (1.0 - alpha) * emb).astype(np.float32)
            self._people[employee_id] = (name, np.vstack([samples, template[None, :]]))
            self._adapted.add(employee_id)
            self._matrix = None
        return True