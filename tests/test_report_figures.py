"""Module figures go through the shared plot_style (issue #49): 300 dpi PNG at the requested path."""

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from smartattend.common.interfaces import EMOTION_LABELS  # noqa: E402
from smartattend.emotion.evaluate import plot_confusion_matrix  # noqa: E402
from smartattend.emotion.train import plot_training_curves  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def assert_300_dpi(path: Path) -> None:
    assert path.is_file()
    with Image.open(path) as image:
        assert image.info["dpi"][0] == pytest.approx(300, abs=1)


def test_emotion_confusion_matrix(tmp_path):
    n = len(EMOTION_LABELS)
    out = tmp_path / "new_folder" / "emotion_confusion_demo.png"
    plot_confusion_matrix(np.eye(n, dtype=int) * 5 + 1, list(EMOTION_LABELS), out, "demo")
    assert_300_dpi(out)


def test_emotion_training_curves(tmp_path):
    history = [
        {"epoch": e, "train_loss": 2.0 / e, "val_loss": 2.1 / e, "train_f1": 0.2 * e, "val_f1": 0.15 * e}
        for e in range(1, 4)
    ]
    out = tmp_path / "curve.png"
    plot_training_curves(history, out, "demo")
    assert_300_dpi(out)


def test_inspection_script_figures(tmp_path):
    spec = importlib.util.spec_from_file_location("inspect_emotion_dataset", REPO_ROOT / "scripts" / "inspect_emotion_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sample = tmp_path / "face.png"
    Image.new("L", (48, 48), 128).save(sample)
    out = tmp_path / "samples.png"
    module.save_sample_grid({label: [sample] for label in EMOTION_LABELS}, out, samples_per_class=2)
    assert_300_dpi(out)


def test_recognition_roc_keeps_figure_name_and_subfolder(tmp_path, monkeypatch):
    pytest.importorskip("timm")
    from smartattend.recognition import evaluate as recognition_evaluate

    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(16, 8))
    emb[8:12] = emb[:4] + 0.01  # the four positive pairs are near-identical
    monkeypatch.setattr(recognition_evaluate, "load_embedder", lambda *a, **k: (None, 112, {}))
    monkeypatch.setattr(recognition_evaluate, "read_pairs", lambda *a, **k: list(range(8)))
    monkeypatch.setattr(recognition_evaluate, "index_pairs", lambda pairs: (list(range(16)), np.arange(8), np.arange(8, 16), labels))
    monkeypatch.setattr(recognition_evaluate, "embed_images", lambda *a, **k: emb)
    monkeypatch.setattr(sys, "argv", [
        "evaluate", "--weights", "demo.pth", "--results-dir", str(tmp_path), "--figure-name", "TV1/roc_demo.png",
    ])
    recognition_evaluate.main()
    assert_300_dpi(tmp_path / "figures" / "TV1" / "roc_demo.png")
