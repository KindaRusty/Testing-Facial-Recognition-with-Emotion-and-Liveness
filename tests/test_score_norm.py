"""Cohort score normalisation (smartattend.recognition.score_norm)."""

import numpy as np
import pytest

from smartattend.recognition import score_norm as sn


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.fixture
def cohort():
    return _unit(np.random.default_rng(0).normal(size=(50, 8))).astype(np.float32)


def test_as_norm_uses_only_the_closest_cohort_members(cohort):
    x = cohort[:1]
    mu_all, _ = sn.CohortNorm(cohort).stats(x)
    mu_top, _ = sn.CohortNorm(cohort, top_k=5).stats(x)
    top5 = np.sort(cohort @ x[0])[::-1][:5]
    assert mu_top[0] == pytest.approx(top5.mean(), abs=1e-6)
    assert mu_top[0] > mu_all[0]


def test_pair_score_is_symmetric(cohort):
    rng = np.random.default_rng(1)
    a, b = _unit(rng.normal(size=(4, 8))), _unit(rng.normal(size=(4, 8)))
    n = sn.CohortNorm(cohort, top_k=10)
    assert np.allclose(n.pair_scores(a, b), n.pair_scores(b, a))


def test_a_face_similar_to_everybody_is_scored_down(cohort):
    """Same raw cosine and spread: the probe with the higher cohort mean gets the lower normalised score."""
    n = sn.CohortNorm(cohort)
    mu_t, sd_t = np.array([0.1]), np.array([0.1])
    generic = n.normalise(0.5, np.array([0.4]), np.array([0.1]), mu_t, sd_t)
    distinctive = n.normalise(0.5, np.array([0.0]), np.array([0.1]), mu_t, sd_t)
    assert generic[0] < distinctive[0]


def test_normalised_gallery_matches_the_evaluation_scorer(cohort):
    rng = np.random.default_rng(3)
    gal = {p: _unit(rng.normal(size=(4, 8))).astype(np.float32) for p in ("A", "B")}
    n = sn.CohortNorm(cohort, top_k=10)
    scorer = n.scorer({p: n.stats(m) for p, m in gal.items()})
    gallery = sn.make_normalised_gallery(n, threshold=-1e9, margin=0.0)
    for p, m in gal.items():
        gallery.enroll(p, p, list(m))
    e = _unit(rng.normal(size=8)).astype(np.float32)
    expected = scorer(gal, e)
    ranked = gallery.rank(e)
    assert {pid: s for s, pid, _ in ranked} == pytest.approx(expected, abs=1e-5)
    assert ranked[0][0] >= ranked[1][0]
    assert gallery.score_of("A", e) == pytest.approx(expected["A"], abs=1e-5)
    assert gallery.identify(e)[0] == ranked[0][1]


# --------------------------------------------------------------------------- #
# App integration: app/gallery.py and pipeline.build_gallery
# --------------------------------------------------------------------------- #
def test_app_gallery_gives_the_same_scores_as_the_evaluation(cohort):
    """app/gallery.py re-implements the formula without torch: it must equal score_norm.CohortNorm."""
    from smartattend.app.gallery import InMemoryGallery

    rng = np.random.default_rng(4)
    gal = {p: _unit(rng.normal(size=(3 + i, 8))).astype(np.float32) for i, p in enumerate("ABC")}
    n = sn.CohortNorm(cohort, top_k=10)
    scorer = n.scorer({p: n.stats(m) for p, m in gal.items()})
    app = InMemoryGallery("cosine", 1.0, top_k=2, min_margin=0.5, cohort=cohort, cohort_k=10)
    for p, m in gal.items():  # people with different sample counts exercise the padding
        app.enroll(p, p, list(m))
    for _ in range(5):
        e = _unit(rng.normal(size=8)).astype(np.float32)
        expected = scorer(gal, e)
        assert {pid: s for s, pid, _ in app.rank(e)} == pytest.approx(expected, abs=1e-4)
        assert app.score_of("B", e) == pytest.approx(expected["B"], abs=1e-4)


def test_app_gallery_without_cohort_is_unchanged():
    from smartattend.app.gallery import InMemoryGallery

    g = InMemoryGallery("cosine", 0.5, top_k=1)
    g.enroll("A", "A", [np.eye(4, dtype=np.float32)[0]])
    assert not g.normalised
    assert g.rank(np.eye(4, dtype=np.float32)[0])[0][0] == pytest.approx(1.0)


def test_cohort_needs_cosine(cohort):
    from smartattend.app.gallery import InMemoryGallery

    with pytest.raises(ValueError):
        InMemoryGallery("euclidean", 1.0, cohort=cohort)


def _rec(tmp_path, **over):
    rec = {"metric": "cosine", "threshold": 0.5, "top_k": 2, "min_margin": 0.05, "score_norm": "asnorm",
           "cohort": str(tmp_path / "cohort.npz"), "cohort_k": 10, "norm_threshold": 3.75, "norm_min_margin": 0.5}
    rec.update(over)
    return rec


def test_build_gallery_uses_the_cohort_built_for_this_model(tmp_path, cohort):
    from smartattend.app.pipeline import build_gallery

    np.savez(tmp_path / "cohort.npz", cohort=cohort, model_tag="m.pth:1:abc")
    gallery, warning = build_gallery(_rec(tmp_path), "m.pth:1:abc")
    assert warning is None and gallery.normalised
    assert gallery.threshold == pytest.approx(3.75) and gallery.min_margin == pytest.approx(0.5)
    assert gallery.cohort_k == 10 and gallery.score_unit == pytest.approx(10.0)


def test_build_gallery_falls_back_to_cosine_for_another_model(tmp_path, cohort):
    from smartattend.app.pipeline import build_gallery

    np.savez(tmp_path / "cohort.npz", cohort=cohort, model_tag="old.pth:1:abc")
    gallery, warning = build_gallery(_rec(tmp_path), "new.pth:1:def")
    assert not gallery.normalised and gallery.threshold == pytest.approx(0.5)
    assert "old.pth" in warning and "rebuild" in warning


def test_build_gallery_missing_cohort_or_off(tmp_path):
    from smartattend.app.pipeline import build_gallery

    gallery, warning = build_gallery(_rec(tmp_path), "m.pth:1:abc")
    assert not gallery.normalised and "build-cohort" in warning
    gallery, warning = build_gallery(_rec(tmp_path, score_norm="none"), "m.pth:1:abc")
    assert not gallery.normalised and warning is None
    gallery, warning = build_gallery(_rec(tmp_path), "dummy")
    assert not gallery.normalised and warning is None
