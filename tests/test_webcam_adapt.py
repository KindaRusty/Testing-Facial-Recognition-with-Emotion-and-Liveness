"""Evaluation protocol of the webcam domain adaptation (smartattend.recognition.webcam_adapt)."""

from pathlib import Path

import numpy as np
import pytest

from smartattend.recognition import webcam_adapt as w


def _frames(person: str, clip: str, n: int, sharp: float = 100.0) -> list[w.Frame]:
    light, dist = clip.split("_")
    return [w.Frame(Path(f"{person}_{clip}_{i}.jpg"), person, light, dist, i * 5, sharp) for i in range(n)]


def test_registration_and_probes_never_overlap_in_time():
    frames = _frames("AAA", "bright_near", 50) + _frames("AAA", "dim_near", 10)
    gallery, probes = w.split_registration(frames)
    reg = gallery["AAA"]
    assert len(reg) == w.REG_SAMPLES
    assert max(f.index for f in reg) < 0.4 * 50 * 5  # first 40 % of the registration clip
    bright_probes = [f for f in probes if f.clip == "bright_near"]
    assert min(f.index for f in bright_probes) >= 25 * 5  # second half only
    assert sum(f.clip == "dim_near" for f in probes) == 10


def test_blurry_frames_are_not_probes():
    frames = _frames("AAA", "bright_near", 40) + _frames("AAA", "dark_near", 5, sharp=w.MIN_SHARPNESS - 1)
    _, probes = w.split_registration(frames)
    assert not any(f.clip == "dark_near" for f in probes)


def test_decide_follows_the_app_rule():
    assert w.decide({"A": 0.80, "B": 0.40}) == "A"
    assert w.decide({"A": w.THRESHOLD - 0.01, "B": 0.10}) is None  # below threshold
    assert w.decide({"A": 0.80, "B": 0.80 - w.MIN_MARGIN / 2}) is None  # ambiguous


def test_evaluate_webcam_counts_wrong_person_and_unknown_accept():
    rng = np.random.default_rng(0)
    base = {p: v / np.linalg.norm(v) for p, v in zip("AB", rng.normal(size=(2, 16)))}
    gal_frames = {p: [w.Frame(Path(f"g{p}{i}"), p, "bright", "near", i, 100) for i in range(2)] for p in "AB"}
    probe_a = w.Frame(Path("pa"), "A", "dim", "near", 0, 100)
    probe_b = w.Frame(Path("pb"), "B", "dim", "near", 0, 100)
    emb = {f.path: base[p] for p, fs in gal_frames.items() for f in fs}
    emb[probe_a.path] = base["A"]  # A recognised as A
    emb[probe_b.path] = base["A"]  # B looks exactly like A -> wrong person
    out = w.evaluate_webcam(emb, gal_frames, [probe_a, probe_b])
    assert out["correct"] == pytest.approx(0.5)
    assert out["wrong_person"] == pytest.approx(0.5)
    # probe_b without B registered is still accepted as A; probe_a without A is accepted only if B ~ A
    assert out["unknown_accepted"] >= 0.5
    only_a = w.evaluate_webcam(emb, gal_frames, [probe_a, probe_b], only={"A"})
    assert only_a["n_probes"] == 1 and only_a["correct"] == 1.0


def test_crop_feed_returns_one_face_then_none():
    feed = w._CropFeed()
    assert feed.detect(None) == []
    feed.next_face = np.zeros((112, 112, 3), np.uint8)
    faces = feed.detect(None)
    assert len(faces) == 1 and faces[0].box == w._CropFeed.BOX
    assert feed.detect(None) == []
