"""Threshold suggestion from recorded webcam scores (no camera needed)."""

import pytest

from smartattend.app.calibration import append_rows, read_rows, summarise, to_config_threshold


def rows(genuine, impostor, metric="cosine", tag="softmax:abc"):
    out = [{"person": "EMP001", "candidate": "EMP001", "score": s, "metric": metric, "model_tag": tag}
           for s in genuine]
    out += [{"person": "EMP001", "candidate": "EMP002", "score": s, "metric": metric, "model_tag": tag}
            for s in impostor]
    return out


def test_separable_scores_give_the_midpoint():
    s = summarise(rows([0.80, 0.85, 0.90], [0.40, 0.50, 0.60]))
    assert s.separable
    assert s.suggested == pytest.approx(0.70)
    assert s.genuine_accept_rate == 1.0 and s.impostor_accept_rate == 0.0


def test_overlapping_scores_cap_the_impostor_rate():
    impostor = [i / 100 for i in range(100)]  # 0.00 .. 0.99
    s = summarise(rows([0.5, 0.985, 0.99], impostor), max_impostor_rate=0.01)
    assert not s.separable
    assert s.impostor_accept_rate <= 0.01
    assert s.suggested == pytest.approx(0.98, abs=1e-6)  # only 0.99 of the impostors gets through
    assert s.genuine_accept_rate == pytest.approx(2 / 3)


def test_euclidean_threshold_is_reported_as_a_distance():
    s = summarise(rows([-0.2, -0.3], [-1.2, -1.0], metric="euclidean"))
    assert s.config_threshold == pytest.approx(0.65)
    assert to_config_threshold(0.4, "cosine") == 0.4


def test_needs_both_kinds_of_scores():
    with pytest.raises(ValueError, match="register at least 2 people"):
        summarise(rows([0.9], []))


def test_csv_round_trip_keeps_the_newest_model(tmp_path):
    path = tmp_path / "webcam_scores.csv"
    append_rows(path, [dict(r, timestamp="t") for r in rows([0.1], [0.2], tag="dummy")])
    append_rows(path, [dict(r, timestamp="t") for r in rows([0.9], [0.3], tag="softmax:abc")])
    kept = read_rows(path)
    assert {r["model_tag"] for r in kept} == {"softmax:abc"} and len(kept) == 2
    assert len(read_rows(path, model_tag="dummy")) == 2
