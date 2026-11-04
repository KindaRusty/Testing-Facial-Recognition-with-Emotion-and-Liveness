"""Contract tests for TorchFaceEmbedder (issue #21).

A randomly initialised EmbeddingNet is saved to a temp folder together with its
.json sidecar, so the tests need neither real weights nor a network.
Merge these into tests/test_interfaces.py (the issue asks for it) or keep the file.
"""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from smartattend.common.interfaces import EMBEDDING_DIM, FACE_SIZE, FaceEmbedder  # noqa: E402
from smartattend.recognition.dataset import build_eval_transform  # noqa: E402
from smartattend.recognition.inference import TorchFaceEmbedder  # noqa: E402
from smartattend.recognition.models import EmbeddingNet  # noqa: E402

INPUT_SIZE = 64
CFG = {
    "recognition": {
        "backbone": "resnet18",
        "embedding_dim": EMBEDDING_DIM,
        "input_size": INPUT_SIZE,
        "weights": "unused.pth",
    }
}


@pytest.fixture(scope="module")
def saved_net(tmp_path_factory):
    folder = tmp_path_factory.mktemp("weights")
    torch.manual_seed(0)
    net = EmbeddingNet(backbone="resnet18", pretrained=False, remove_maxpool=True).eval()
    pth = folder / "toy_best.pth"
    torch.save(net.state_dict(), pth)
    pth.with_suffix(".json").write_text(
        json.dumps({"backbone": "resnet18", "emb_dim": EMBEDDING_DIM, "input_size": INPUT_SIZE, "remove_maxpool": True}),
        encoding="utf-8",
    )
    return net, pth


def _face(seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)


def test_is_a_face_embedder(saved_net):
    _, pth = saved_net
    assert isinstance(TorchFaceEmbedder(pth, cfg=CFG, device="cpu"), FaceEmbedder)


def test_output_contract(saved_net):
    _, pth = saved_net
    vec = TorchFaceEmbedder(pth, cfg=CFG, device="cpu").embed(_face())
    assert vec.shape == (EMBEDDING_DIM,)
    assert vec.dtype == np.float32
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4


def test_same_face_same_embedding_different_faces_differ(saved_net):
    _, pth = saved_net
    emb = TorchFaceEmbedder(pth, cfg=CFG, device="cpu")
    assert np.allclose(emb.embed(_face(1)), emb.embed(_face(1)), atol=1e-6)
    assert not np.allclose(emb.embed(_face(1)), emb.embed(_face(2)), atol=1e-3)


def test_preprocessing_matches_training_eval_transform(saved_net):
    net, pth = saved_net
    face = _face(3)
    x = build_eval_transform(INPUT_SIZE)(Image.fromarray(face)).unsqueeze(0)
    with torch.no_grad():
        expected = net.embed_normalized(x)[0].numpy()
    got = TorchFaceEmbedder(pth, cfg=CFG, device="cpu").embed(face)
    assert np.allclose(got, expected, atol=1e-5)


def test_flip_tta_keeps_the_contract(saved_net):
    _, pth = saved_net
    vec = TorchFaceEmbedder(pth, cfg=CFG, device="cpu", flip_tta=True).embed(_face(4))
    assert vec.shape == (EMBEDDING_DIM,) and vec.dtype == np.float32
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4


def test_bad_input_raises(saved_net):
    _, pth = saved_net
    emb = TorchFaceEmbedder(pth, cfg=CFG, device="cpu")
    with pytest.raises(ValueError):
        emb.embed(np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.uint8))  # no channel axis
    with pytest.raises(ValueError):
        emb.embed(np.zeros((FACE_SIZE, FACE_SIZE, 3), dtype=np.float32))  # not uint8


def test_missing_sidecar_is_an_error(saved_net, tmp_path):
    net, _ = saved_net
    pth = tmp_path / "orphan.pth"
    torch.save(net.state_dict(), pth)
    with pytest.raises(FileNotFoundError):
        TorchFaceEmbedder(pth, cfg=CFG, device="cpu")


def test_missing_weights_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        TorchFaceEmbedder(tmp_path / "nope.pth", cfg=CFG, device="cpu")