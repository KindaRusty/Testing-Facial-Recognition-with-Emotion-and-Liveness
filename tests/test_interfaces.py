"""Contract tests: any real model must pass the same checks as the dummies.

When a member finishes a real model, add it to the parametrize lists below.
"""

import numpy as np
import pytest

from smartattend.common.config import load_config, resolve
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness
from smartattend.common.interfaces import EMBEDDING_DIM, EMOTION_LABELS, FACE_SIZE
from smartattend.common.metrics import similarity_score


@pytest.fixture
def face():
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)


@pytest.mark.parametrize("embedder", [DummyEmbedder()])
def test_embedder_contract(embedder, face):
    emb = embedder.embed(face)
    assert emb.shape == (EMBEDDING_DIM,)
    assert emb.dtype == np.float32
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-4)


@pytest.mark.parametrize("checker", [DummyLiveness()])
def test_liveness_contract(checker, face):
    result = checker.check(face)
    assert isinstance(result.is_real, bool)
    assert 0.0 <= result.score <= 1.0


@pytest.mark.parametrize("classifier", [DummyEmotion()])
def test_emotion_contract(classifier, face):
    result = classifier.predict(face)
    assert result.label in EMOTION_LABELS
    assert result.probs.shape == (len(EMOTION_LABELS),)
    assert np.isclose(result.probs.sum(), 1.0, atol=1e-4)


def test_similarity_higher_means_same_person():
    a = np.array([1.0, 0.0])
    near, far = np.array([0.9, 0.1]), np.array([0.0, 1.0])
    for metric in ("cosine", "euclidean"):
        assert similarity_score(a, near, metric) > similarity_score(a, far, metric)


def test_config_loads_and_paths_resolve():
    cfg = load_config()
    assert cfg["face"]["size"] == FACE_SIZE
    assert cfg["recognition"]["embedding_dim"] == EMBEDDING_DIM
    assert tuple(cfg["emotion"]["labels"]) == EMOTION_LABELS
    assert resolve(cfg["paths"]["data_root"]).is_absolute()
