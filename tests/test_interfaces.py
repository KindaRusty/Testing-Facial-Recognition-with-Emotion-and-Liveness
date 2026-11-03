"""Contract tests: any real model must pass the same checks as the dummies.

When a member finishes a real model, add it to the parametrize lists below.
"""

import numpy as np
import pytest

from smartattend.common.config import load_config, resolve
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness
from smartattend.common.interfaces import EMBEDDING_DIM, EMOTION_LABELS, FACE_SIZE
from smartattend.common.metrics import similarity_score
from smartattend.emotion.inference import TorchEmotionClassifier, ema_smooth

_emotion_classifiers = [DummyEmotion()]
_resnet_weights = resolve("weights/emotion/resnet18_best.pth")
if _resnet_weights.is_file():
    _emotion_classifiers.append(TorchEmotionClassifier(_resnet_weights))
_mini_xception_weights = resolve("weights/emotion/mini_xception_best.pth")
if _mini_xception_weights.is_file():
    _emotion_classifiers.append(TorchEmotionClassifier(_mini_xception_weights))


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


@pytest.mark.parametrize("classifier", _emotion_classifiers)
def test_emotion_contract(classifier, face):
    result = classifier.predict(face)
    assert result.label in EMOTION_LABELS
    assert result.probs.shape == (len(EMOTION_LABELS),)
    assert np.isclose(result.probs.sum(), 1.0, atol=1e-4)


def test_ema_smoothing():
    prev = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    new = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # First frame (no history): returns new probabilities
    init = ema_smooth(None, new)
    np.testing.assert_allclose(init, new)

    # Subsequent frame: p = 0.7 * prev + 0.3 * new
    smoothed = ema_smooth(prev, new, alpha=0.3)
    expected = np.array([0.7, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(smoothed, expected, atol=1e-5)
    assert np.isclose(smoothed.sum(), 1.0, atol=1e-5)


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


def test_emotion_icons_contract():
    from PIL import Image

    assets_dir = resolve("src/smartattend/app/assets/emotions")
    for label in EMOTION_LABELS:
        icon_path = assets_dir / f"{label}.png"
        assert icon_path.is_file(), f"Missing emotion icon: {icon_path}"
        with Image.open(icon_path) as img:
            assert img.size == (72, 72)
            assert img.format == "PNG" 
