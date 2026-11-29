"""In-memory face gallery: stand-in for Hung's FaceDatabase (issue #20), same enroll/identify idea, no SQLite.

Every registration sample is kept (no averaging): a person's score is the mean of their `top_k`
best sample scores, so one frontal sample is not blurred by the head-turn samples. A match also
needs a `min_margin` lead over the second-best person, so a face cannot flip between two
look-alike employees. The video thread calls identify() while the GUI thread enrolls, hence the lock.

Adaptive template (issue #16 B): adapt() keeps one extra, slowly updated sample per person that
follows appearance changes (hat, glasses, lighting). It is just one more sample for the top_k score.

Cohort score normalisation (Kien's innovation, recognition.score_norm: asnorm): with a `cohort` of
stranger embeddings, every raw cosine s between a face e and a registration sample t becomes

    z = 1/2 * [ (s - mu_e) / sd_e + (s - mu_t) / sd_t ]

where mu_x, sd_x are the mean / std of x's cosines to its `cohort_k` closest cohort members
(adaptive S-norm). A webcam face that looks like everybody is scored down, so it is less often given
to a look-alike colleague. Threshold and margin are then in z units (recognition.norm_threshold /
norm_min_margin); the evaluation is in recognition/score_norm.py.
"""

from __future__ import annotations

import threading

import numpy as np

from smartattend.common.metrics import l2_normalize, similarity_score

# Adaptive template (#16 B): template <- normalize(ALPHA * template + (1 - ALPHA) * new_embedding),
# only when the face is identified as that person with score >= threshold + MARGIN.
ADAPT_ALPHA = 0.9
ADAPT_MARGIN = 0.1
# add_samples(): at most this many samples per person (8 per capture: the registration + 3 additions)
MAX_SAMPLES = 32


def cohort_stats(x: np.ndarray, cohort: np.ndarray, k: int | None) -> tuple[np.ndarray, np.ndarray]:
    """(mu, sd) of each row of x against its k closest cohort members (all members if k is None)."""
    c = np.atleast_2d(x).astype(np.float32) @ cohort.T
    if k is not None and k < c.shape[1]:
        c = np.partition(c, c.shape[1] - k, axis=1)[:, -k:]
    return c.mean(axis=1), c.std(axis=1) + 1e-6


class InMemoryGallery:
    def __init__(self, metric: str = "cosine", threshold: float = 0.45, top_k: int = 1, min_margin: float = 0.0,
                 cohort: np.ndarray | None = None, cohort_k: int | None = None, score_unit: float = 1.0):
        if cohort is not None:
            if metric != "cosine":
                raise ValueError("cohort score normalisation needs the cosine metric")
            cohort = l2_normalize(np.asarray(cohort, dtype=np.float32))
            if cohort.ndim != 2 or len(cohort) < 2:
                raise ValueError("cohort must be (N >= 2, dim)")
        self.cohort = cohort
        self.cohort_k = int(cohort_k) if cohort_k else None
        # how many score units one cosine step is worth: scales adapt()'s ADAPT_MARGIN (1.0 = raw cosine)
        self.score_unit = float(score_unit)
        self.metric = metric
        # similarity_score is "higher = more similar" for both metrics (euclidean -> -distance),
        # so a distance threshold from the ROC curve is negated to compare the same way
        self.min_score = threshold if metric == "cosine" else -threshold
        self.top_k = max(1, int(top_k))
        self.min_margin = float(min_margin)
        self._people: dict[str, tuple[str, np.ndarray]] = {}  # employee_id -> (name, (n_samples, dim))
        self._lock = threading.Lock()
        self._adapted: set[str] = set()  # people whose LAST sample row is the adaptive template
        self._first_count: dict[str, int] = {}  # samples from the first registration (kept by add_samples)
        # rank() scores everyone with one matrix product instead of one call per person (8 samples each,
        # per face per frame): 5 people 115 -> 18 us, 50 people 1.2 ms -> 39 us, 200 people 5-15 ms -> 0.18 ms.
        # (ids, names, samples padded to (people * max_samples, dim), valid (people, max_samples));
        # rebuilt lazily after enroll() / adapt(), always under the lock
        # + per-sample cohort statistics (mu, sd), each (people, max_samples), when normalising
        self._matrix: tuple | None = None

    @property
    def normalised(self) -> bool:
        return self.cohort is not None

    def _normalise(self, scores: np.ndarray, embedding: np.ndarray, mu_t, sd_t) -> np.ndarray:
        mu_e, sd_e = cohort_stats(embedding, self.cohort, self.cohort_k)
        return 0.5 * ((scores - mu_e[0]) / sd_e[0] + (scores - mu_t) / sd_t)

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
            self._first_count[employee_id] = len(embeddings)
            self._matrix = None

    def samples_of(self, employee_id: str) -> list[np.ndarray]:
        """This person's registration samples (without the adaptive template), e.g. to save them."""
        with self._lock:
            person = self._people.get(employee_id)
            if person is None:
                raise KeyError(employee_id)
            samples = person[1][:-1] if employee_id in self._adapted else person[1]
            return [row.copy() for row in samples]

    def add_samples(self, employee_id: str, embeddings: list[np.ndarray], max_samples: int = MAX_SAMPLES) -> int:
        """Add photos to a registered person (e.g. taken in a dark room); returns their new sample count.

        The oldest added samples are dropped beyond `max_samples` (the first registration is kept),
        so repeated additions cannot slow every frame down. The adaptive template stays the last row.
        """
        if not embeddings:
            raise ValueError("add_samples() needs at least one embedding")
        new = l2_normalize(np.stack(embeddings)).astype(np.float32)
        with self._lock:
            person = self._people.get(employee_id)
            if person is None:
                raise KeyError(employee_id)
            name, samples = person
            template = None
            if employee_id in self._adapted:
                samples, template = samples[:-1], samples[-1:]
            samples = np.vstack([samples, new])
            if len(samples) > max_samples:
                first = self._first_count.get(employee_id, 0)
                keep_first = min(first, max_samples)
                samples = np.vstack([samples[:keep_first], samples[len(samples) - (max_samples - keep_first):]])
            if template is not None:
                samples = np.vstack([samples, template])
            self._people[employee_id] = (name, samples)
            self._matrix = None
            return len(samples) - (template is not None)

    def _score(self, samples: np.ndarray, embedding: np.ndarray) -> float:
        """One person's score: mean of their top_k sample scores."""
        scores = similarity_score(samples, embedding[None, :], self.metric)
        if self.normalised:
            emb = l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
            scores = self._normalise(samples @ emb, emb, *cohort_stats(samples, self.cohort, self.cohort_k))
        scores = np.sort(scores)[::-1]
        return float(scores[: self.top_k].mean())

    def score_of(self, employee_id: str, embedding: np.ndarray) -> float | None:
        person = self._people.get(employee_id)
        return self._score(person[1], embedding) if person else None

    def _all_samples(self) -> tuple:
        """Every person's samples in one padded matrix (call with the lock held)."""
        if self._matrix is None:
            people = list(self._people.items())
            rows = max(len(samples) for _, (_, samples) in people)
            padded = np.zeros((len(people), rows, people[0][1][1].shape[1]), dtype=np.float32)
            valid = np.zeros((len(people), rows), dtype=bool)
            for i, (_, (_, samples)) in enumerate(people):
                padded[i, : len(samples)] = samples
                valid[i, : len(samples)] = True
            stats = None
            if self.normalised:
                mu, sd = cohort_stats(padded.reshape(-1, padded.shape[2]), self.cohort, self.cohort_k)
                stats = (mu.reshape(valid.shape), np.where(valid, sd.reshape(valid.shape), 1.0))
            self._matrix = ([pid for pid, _ in people], [name for _, (name, _) in people],
                            padded.reshape(-1, padded.shape[2]), valid, stats)
        return self._matrix

    def rank(self, embedding: np.ndarray) -> list[tuple[float, str, str]]:
        """(score, employee_id, name) of every person, best first: the scores of _score() per person
        (same order, scores within float32 rounding; tests/test_gallery_rank.py)."""
        with self._lock:
            if not self._people:
                return []
            ids, names, samples, valid, stats = self._all_samples()
            if self.metric == "cosine":  # samples are L2-normalised by enroll()/adapt(): a dot product is the cosine
                emb = l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
                scores = samples @ emb
            else:
                scores = similarity_score(samples, embedding[None, :], self.metric)
            scores = scores.reshape(valid.shape)
            if stats is not None:
                scores = self._normalise(scores, emb, *stats)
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
        if winner != employee_id or score is None or score < self.min_score + margin * self.score_unit:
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