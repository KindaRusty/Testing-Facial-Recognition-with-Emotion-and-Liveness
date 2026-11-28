"""InMemoryGallery.rank() scores everyone with one matrix product: it must give the per-person
scores of _score() (top_k mean) in the same order, for any gallery. A BLAS dot product adds in
another order than similarity_score's elementwise sum, so scores agree to float32 rounding (~1e-7)."""

import numpy as np
import pytest

from smartattend.app.gallery import InMemoryGallery


def per_person(gallery, embedding):  # the previous implementation, one call per person
    return sorted(((gallery._score(s, embedding), pid, name) for pid, (name, s) in gallery._people.items()),
                  reverse=True)


def assert_same_ranking(got, expected):
    assert [(pid, name) for _, pid, name in got] == [(pid, name) for _, pid, name in expected]
    np.testing.assert_allclose([s for s, _, _ in got], [s for s, _, _ in expected], rtol=0, atol=1e-6)


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
@pytest.mark.parametrize("top_k", [1, 2, 3, 10])
def test_rank_matches_the_per_person_scores(metric, top_k):
    rng = np.random.default_rng(top_k)
    gallery = InMemoryGallery(metric, 0.5, top_k=top_k)
    for i in range(30):  # uneven sample counts, some below top_k
        gallery.enroll(f"E{i:02d}", f"P{i}", list(rng.normal(size=(int(rng.integers(1, 9)), 64)).astype(np.float32)))
    for _ in range(20):
        query = rng.normal(size=64).astype(np.float32)
        query /= np.linalg.norm(query)
        assert_same_ranking(gallery.rank(query), per_person(gallery, query))


def test_rank_sees_new_people_and_adaptive_templates():
    rng = np.random.default_rng(0)
    a = rng.normal(size=32).astype(np.float32)
    a /= np.linalg.norm(a)
    gallery = InMemoryGallery("cosine", 0.5, top_k=2)
    assert gallery.rank(a) == []
    gallery.enroll("E1", "Alice", [a, a])
    assert_same_ranking(gallery.rank(a), [(1.0, "E1", "Alice")])
    gallery.enroll("E2", "Bob", [-a])  # the cached matrix must be rebuilt
    assert_same_ranking(gallery.rank(a), [(1.0, "E1", "Alice"), (-1.0, "E2", "Bob")])
    assert gallery.adapt("E1", a)  # adds a third sample row to E1
    assert_same_ranking(gallery.rank(a), per_person(gallery, a))
