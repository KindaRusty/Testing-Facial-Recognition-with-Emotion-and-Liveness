"""Model loader (issue #51): real wrappers follow the training preprocessing, missing weights fall back loudly.

Uses tiny randomly initialised models saved to a temp folder, so no real weights are needed.
Needs torch + timm (pip install -r requirements.txt).
"""

import copy
import importlib.machinery
import json
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from smartattend.app import models_loader  # noqa: E402
from smartattend.app.models_loader import load_models  # noqa: E402
from smartattend.app.torch_models import IMAGENET_MEAN, IMAGENET_STD, TorchFaceEmbedder  # noqa: E402
from smartattend.common.config import load_config  # noqa: E402
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness  # noqa: E402
from smartattend.common.interfaces import EMBEDDING_DIM, EMOTION_LABELS, FACE_SIZE  # noqa: E402
from smartattend.emotion.inference import TorchEmotionClassifier  # noqa: E402
from smartattend.emotion.models import MiniXception  # noqa: E402
from smartattend.recognition.models import EmbeddingNet  # noqa: E402


@pytest.fixture
def face():
    return np.random.default_rng(0).integers(0, 256, (FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def weights_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("weights")
    torch.manual_seed(0)
    rec = EmbeddingNet("resnet18", pretrained=False, remove_maxpool=True)
    torch.save(rec.state_dict(), root / "softmax_best.pth")
    (root / "softmax_best.json").write_text(json.dumps(
        {"backbone": "resnet18", "emb_dim": EMBEDDING_DIM, "input_size": 64, "remove_maxpool": True}))
    torch.save({
        "epoch": 3,
        "model_name": "mini_xception",
        "model_state_dict": MiniXception().state_dict(),
        "val_f1": np.float64(0.5664),  # sklearn returns numpy scalars: the safe loader must accept them
        "labels": list(EMOTION_LABELS),
    }, root / "mini_xception_best.pth")
    return root


@pytest.fixture
def real_cfg(weights_dir, tmp_path, monkeypatch):
    # These tests cover the app's own recognition wrapper (torch_models.py): pretend Hung's
    # recognition/inference.py is not merged yet, so they pass before and after it lands
    monkeypatch.setattr(models_loader, "RECOGNITION_MODULE", "smartattend.recognition._not_merged_yet")
    cfg = copy.deepcopy(load_config())
    cfg["app"]["use_dummy_models"] = False
    cfg["recognition"]["weights"] = str(weights_dir / "softmax_best.pth")
    cfg["emotion"]["weights"] = str(weights_dir / "mini_xception_best.pth")
    cfg["liveness"]["weights"] = str(tmp_path / "missing" / "mobilenetv3_best.pth")
    return cfg


# ---- Wrappers ------------------------------------------------------------------------------

def test_face_embedder_contract_and_settings_from_json(weights_dir, face):
    embedder = TorchFaceEmbedder(weights_dir / "softmax_best.pth", load_config()["recognition"])
    assert embedder.input_size == 64
    emb = embedder.embed(face)
    assert emb.shape == (EMBEDDING_DIM,) and emb.dtype == np.float32
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-4)
    np.testing.assert_allclose(embedder.embed(face), emb, atol=1e-6)  # eval mode: deterministic


def test_face_embedder_preprocessing_matches_training(weights_dir):
    embedder = TorchFaceEmbedder(weights_dir / "softmax_best.pth", load_config()["recognition"])
    grey = np.full((FACE_SIZE, FACE_SIZE, 3), 128, dtype=np.uint8)
    x = embedder.preprocess(grey)
    assert x.shape == (3, 64, 64) and x.dtype == np.float32
    np.testing.assert_allclose(x[:, 0, 0], (128 / 255 - IMAGENET_MEAN) / IMAGENET_STD, atol=1e-5)


def test_face_embedder_rejects_a_training_checkpoint(tmp_path):
    torch.save({"model": {}, "optimizer": {}}, tmp_path / "softmax_last.pth")
    with pytest.raises(ValueError, match="full training checkpoint"):
        TorchFaceEmbedder(tmp_path / "softmax_last.pth", load_config()["recognition"])


def test_emotion_classifier_contract(weights_dir, face):
    classifier = TorchEmotionClassifier(weights_dir / "mini_xception_best.pth", load_config()["emotion"])
    assert classifier.model_name == "mini_xception"
    result = classifier.predict(face)
    assert result.label in EMOTION_LABELS
    assert result.probs.shape == (len(EMOTION_LABELS),) and result.probs.dtype == np.float32
    assert np.isclose(result.probs.sum(), 1.0, atol=1e-4)
    assert result.label == EMOTION_LABELS[int(np.argmax(result.probs))]


def test_emotion_preprocessing_is_grey_48_in_minus1_1(weights_dir, face):
    classifier = TorchEmotionClassifier(weights_dir / "mini_xception_best.pth", load_config()["emotion"])
    x = classifier.preprocess(face)
    assert x.shape == (1, 48, 48) and x.dtype == np.float32
    assert -1.0 <= x.min() and x.max() <= 1.0
    white = classifier.preprocess(np.full((FACE_SIZE, FACE_SIZE, 3), 255, dtype=np.uint8))
    np.testing.assert_allclose(white, 1.0, atol=1e-6)


def test_emotion_checkpoint_with_other_label_order_is_refused(tmp_path):
    torch.save({"model_state_dict": MiniXception().state_dict(), "labels": list(reversed(EMOTION_LABELS))},
               tmp_path / "bad.pth")
    with pytest.raises(ValueError, match="label order"):
        TorchEmotionClassifier(tmp_path / "bad.pth", load_config()["emotion"])


# ---- load_models ---------------------------------------------------------------------------

def test_dummy_switch_gives_dummies_without_warnings():
    cfg = copy.deepcopy(load_config())
    cfg["app"]["use_dummy_models"] = True
    models = load_models(cfg)
    assert isinstance(models.embedder, DummyEmbedder)
    assert isinstance(models.liveness, DummyLiveness)
    assert isinstance(models.emotion, DummyEmotion)
    assert models.warnings == []


def test_real_models_where_weights_exist_dummy_with_warning_elsewhere(real_cfg):
    models = load_models(real_cfg)
    assert isinstance(models.embedder, TorchFaceEmbedder)
    assert isinstance(models.emotion, TorchEmotionClassifier)
    assert isinstance(models.liveness, DummyLiveness)
    [warning] = models.warnings
    assert warning.startswith("Liveness: weights not found") and "DUMMY" in warning


def test_broken_weights_fall_back_with_a_warning(real_cfg, tmp_path):
    broken = tmp_path / "broken.pth"
    broken.write_bytes(b"not a checkpoint")
    real_cfg["emotion"]["weights"] = str(broken)
    models = load_models(real_cfg)
    assert isinstance(models.emotion, DummyEmotion)
    assert any(w.startswith("Emotion: could not load") for w in models.warnings)


def test_build_pipeline_exposes_loader_warnings(real_cfg, tmp_path):
    pytest.importorskip("mediapipe")
    from smartattend.app.pipeline import build_pipeline

    real_cfg["paths"]["database"] = str(tmp_path / "smartattend.db")
    real_cfg["recognition"]["score_norm"] = "none"  # this test is about the model loader's warnings only
    pipeline = build_pipeline(real_cfg)
    try:
        assert isinstance(pipeline.embedder, TorchFaceEmbedder)
        assert len(pipeline.warnings) == 1 and pipeline.warnings[0].startswith("Liveness")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert pipeline(0, frame) == []  # no face in a black frame, but the whole chain runs
    finally:
        pipeline.close()


def test_missing_json_falls_back_to_config_and_warns_on_screen(weights_dir, real_cfg, tmp_path, face):
    """Without softmax_best.json the model must still match training (remove_maxpool) and say so in the GUI."""
    import shutil

    shutil.copy(weights_dir / "softmax_best.pth", tmp_path / "softmax_best.pth")  # no .json next to it
    real_cfg["recognition"]["weights"] = str(tmp_path / "softmax_best.pth")
    models = load_models(real_cfg)
    assert isinstance(models.embedder, TorchFaceEmbedder)
    with_json = TorchFaceEmbedder(weights_dir / "softmax_best.pth", load_config()["recognition"])
    np.testing.assert_allclose(models.embedder.embed(face), with_json.embed(face), atol=1e-5)
    assert any(w.startswith("Recognition: no softmax_best.json") for w in models.warnings)


# ---- Owners' inference classes plug in without changing the loader --------------------------

def _fake_owner_module(monkeypatch, name, cls_name, cls):
    """Put a stand-in for a teammate's inference.py into sys.modules, as if their PR had been merged."""
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    setattr(module, cls_name, cls)
    monkeypatch.setitem(sys.modules, name, module)


class FakeLivenessChecker(DummyLiveness):
    def __init__(self, weights_path, cfg, device):
        self.weights_path, self.cfg, self.device = weights_path, cfg, device


def test_liveness_owner_class_is_used_when_its_module_exists(real_cfg, tmp_path, monkeypatch):
    weights = tmp_path / "mobilenetv3_best.pth"
    weights.write_bytes(b"weights from Hieu")
    real_cfg["liveness"]["weights"] = str(weights)
    _fake_owner_module(monkeypatch, models_loader.LIVENESS_MODULE, "TorchLivenessChecker", FakeLivenessChecker)

    models = load_models(real_cfg)
    assert isinstance(models.liveness, FakeLivenessChecker)
    assert models.liveness.weights_path == weights  # resolved path, whole config, CPU
    assert models.liveness.cfg is real_cfg and models.liveness.device == "cpu"
    assert models.warnings == []


def test_liveness_weights_without_owner_class_stay_dummy_with_warning(real_cfg, tmp_path, monkeypatch):
    weights = tmp_path / "mobilenetv3_best.pth"
    weights.write_bytes(b"weights from Hieu")
    real_cfg["liveness"]["weights"] = str(weights)
    monkeypatch.setattr(models_loader, "LIVENESS_MODULE", "smartattend.liveness._not_merged_yet")

    models = load_models(real_cfg)
    assert isinstance(models.liveness, DummyLiveness)
    [warning] = models.warnings
    assert warning.startswith("Liveness:") and "no loader for it yet" in warning


def test_owner_class_that_fails_falls_back_with_the_error_on_screen(real_cfg, tmp_path, monkeypatch):
    class WrongSignature(DummyLiveness):
        def __init__(self, cfg):  # does not accept (weights_path, cfg=, device=)
            pass

    weights = tmp_path / "mobilenetv3_best.pth"
    weights.write_bytes(b"weights from Hieu")
    real_cfg["liveness"]["weights"] = str(weights)
    _fake_owner_module(monkeypatch, models_loader.LIVENESS_MODULE, "TorchLivenessChecker", WrongSignature)

    models = load_models(real_cfg)
    assert type(models.liveness) is DummyLiveness
    assert any(w.startswith("Liveness: could not load") and "TypeError" in w for w in models.warnings)


def test_recognition_owner_class_replaces_the_app_wrapper(real_cfg, monkeypatch):
    class OwnerEmbedder(DummyEmbedder):
        def __init__(self, weights_path, cfg, device):
            self.weights_path = weights_path

    monkeypatch.setattr(models_loader, "RECOGNITION_MODULE", "smartattend.recognition.inference")
    _fake_owner_module(monkeypatch, "smartattend.recognition.inference", "TorchFaceEmbedder", OwnerEmbedder)

    models = load_models(real_cfg)
    assert isinstance(models.embedder, OwnerEmbedder)
    assert models.embedder.weights_path.name == "softmax_best.pth"


def test_owner_class_lookup_for_missing_modules():
    assert models_loader.owner_class("smartattend.liveness._not_merged_yet", "X") is None
    assert models_loader.owner_class("no_such_package.inference", "X") is None
    getter = models_loader.owner_class("smartattend.emotion.inference", "TorchEmotionClassifier")
    assert getter() is TorchEmotionClassifier
