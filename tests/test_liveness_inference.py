"""TorchLivenessChecker contract (TV2): score = P(real), class index read from the checkpoint.

Uses a randomly initialised MobileNetV3-Small saved like liveness/train.py does, so no real
weights are needed.
"""

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

from smartattend.app import models_loader  # noqa: E402
from smartattend.common.config import load_config  # noqa: E402
from smartattend.common.interfaces import FACE_SIZE, LivenessChecker, LivenessResult  # noqa: E402
from smartattend.liveness.inference import TorchLivenessChecker  # noqa: E402

ARCH = "mobilenetv3_small_100"
CFG = {"liveness": {"backbone": ARCH, "input_size": 112, "threshold": 0.5}}


def _save(path, class_to_idx, img_size=112, state_dict=None):
    if state_dict is None:
        torch.manual_seed(0)
        state_dict = timm.create_model(ARCH, pretrained=False, num_classes=2).state_dict()
    torch.save({"state_dict": state_dict, "class_to_idx": class_to_idx,
                "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "img_size": img_size}, path)
    return state_dict


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    root = tmp_path_factory.mktemp("liveness")
    sd = _save(root / "live0.pth", {"live": 0, "spoof": 1})
    _save(root / "live1.pth", {"live": 1, "spoof": 0}, state_dict=sd)
    return root


@pytest.fixture
def face():
    return np.random.default_rng(0).integers(0, 256, (FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)


def test_is_a_liveness_checker_with_probability_score(ckpts, face):
    checker = TorchLivenessChecker(ckpts / "live0.pth", cfg=CFG, device="cpu")
    assert isinstance(checker, LivenessChecker)
    result = checker.check(face)
    assert isinstance(result, LivenessResult)
    assert 0.0 <= result.score <= 1.0
    assert result.is_real == (result.score >= 0.5)


def test_live_class_index_comes_from_the_checkpoint(ckpts, face):
    s0 = TorchLivenessChecker(ckpts / "live0.pth", cfg=CFG).score(face)
    s1 = TorchLivenessChecker(ckpts / "live1.pth", cfg=CFG).score(face)
    assert s0 + s1 == pytest.approx(1.0, abs=1e-5)  # same weights, live/spoof indices swapped


def test_threshold_from_config(ckpts, face):
    cfg = copy.deepcopy(CFG)
    cfg["liveness"]["threshold"] = 1.01  # nothing can reach it
    assert not TorchLivenessChecker(ckpts / "live0.pth", cfg=cfg).check(face).is_real


def test_img_size_from_checkpoint_wins_over_config(tmp_path, face):
    _save(tmp_path / "big.pth", {"live": 0, "spoof": 1}, img_size=224)
    checker = TorchLivenessChecker(tmp_path / "big.pth", cfg=CFG)
    assert checker.img_size == 224
    assert 0.0 <= checker.check(face).score <= 1.0


def test_rejects_a_file_that_is_not_a_train_py_checkpoint(tmp_path):
    torch.save({"weights": 1}, tmp_path / "other.pth")
    with pytest.raises(ValueError):
        TorchLivenessChecker(tmp_path / "other.pth", cfg=CFG)


def test_app_loader_uses_it(ckpts):
    cfg = copy.deepcopy(load_config())
    cfg["app"]["use_dummy_models"] = False
    cfg["liveness"]["weights"] = str(ckpts / "live0.pth")
    cfg["recognition"]["weights"] = str(ckpts / "missing.pth")
    cfg["emotion"]["weights"] = str(ckpts / "missing.pth")
    models = models_loader.load_models(cfg)
    assert isinstance(models.liveness, TorchLivenessChecker)
    assert not any(w.startswith("Liveness") for w in models.warnings)
