"""Shared report figure style (issue #49). Rendered with the Agg backend, written to a temp folder."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from smartattend.common.interfaces import EMOTION_LABELS  # noqa: E402
from smartattend.common.plot_style import (  # noqa: E402
    FIGURES_DIR,
    PALETTE,
    apply_style,
    auc_trapezoid,
    plot_confusion,
    plot_curves,
    plot_roc,
    save_fig,
)


@pytest.fixture(autouse=True)
def style():
    apply_style()
    yield
    plt.close("all")


def test_apply_style_sets_palette_and_dpi():
    assert plt.rcParams["savefig.dpi"] == 300
    assert [c["color"] for c in plt.rcParams["axes.prop_cycle"]] == PALETTE
    apply_style()  # calling twice must not fail (colormap already registered)


def test_save_fig_writes_300_dpi_png_into_subfolder(tmp_path):
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.plot([0, 1], [0, 1])
    out = save_fig(fig, "demo", subdir="TV1", root=tmp_path)
    assert out == tmp_path / "TV1" / "demo.png" and out.is_file()
    dpi = Image.open(out).info["dpi"]
    assert dpi[0] == pytest.approx(300, abs=1)
    assert save_fig(fig, "demo.png", root=tmp_path) == tmp_path / "demo.png"


def test_default_folder_is_results_figures():
    assert FIGURES_DIR.parts[-2:] == ("results", "figures")


def test_auc_trapezoid():
    assert auc_trapezoid([0, 0, 1], [0, 1, 1]) == pytest.approx(1.0)
    assert auc_trapezoid([0, 1], [0, 1]) == pytest.approx(0.5)


def test_plot_roc_labels_auc_and_keeps_colour_order(tmp_path):
    fig, ax = plot_roc(
        {"Perfect": ([0, 0, 1], [0, 1, 1]), "Given": ([0, 1], [0, 1], 0.777)},
        operating_points={"Perfect": (0.0, 1.0)},
    )
    labels = ax.get_legend_handles_labels()[1]
    assert labels == ["Chance", "Perfect (AUC = 1.000)", "Given (AUC = 0.777)"]
    data_lines = [line for line in ax.get_lines() if line.get_label() in labels[1:]]
    assert [line.get_color() for line in data_lines] == PALETTE[:2]
    assert save_fig(fig, "roc", root=tmp_path).is_file()


def test_too_many_series_is_an_error_not_a_reused_colour():
    curves = {f"m{i}": ([0, 1], [0, 1]) for i in range(len(PALETTE) + 1)}
    with pytest.raises(ValueError):
        plot_roc(curves)


def test_plot_confusion_normalises_rows(tmp_path):
    n = len(EMOTION_LABELS)
    cm = np.eye(n) * 40 + 2
    cm[1] = 0  # a class with no samples must not divide by zero
    fig, ax = plot_confusion(cm, EMOTION_LABELS)
    matrix = ax.images[0].get_array()
    np.testing.assert_allclose(matrix.sum(axis=1)[[0, 2]], 1.0)
    assert matrix[1].sum() == 0
    assert len(ax.texts) == n * n
    assert [t.get_text() for t in ax.get_xticklabels()] == list(EMOTION_LABELS)
    assert save_fig(fig, "cm", root=tmp_path).is_file()


def test_plot_confusion_counts_and_shape_check():
    fig, ax = plot_confusion([[5, 1], [2, 7]], ["a", "b"], normalize=False)
    assert [t.get_text() for t in ax.texts] == ["5", "1", "2", "7"]
    with pytest.raises(ValueError):
        plot_confusion([[1, 2], [3, 4]], ["a", "b", "c"])


def test_plot_curves_marks_best_epoch_on_given_axes(tmp_path):
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(9, 3.5))
    plot_curves({"train loss": [1.0, 0.6, 0.4], "val loss": [1.1, 0.8, 0.9]}, ax=loss_ax,
                ylabel="Loss", best="val loss", best_mode="min")
    plot_curves({"val acc": [0.3, 0.5, 0.45]}, ax=acc_ax, ylabel="Accuracy", best="val acc")
    assert loss_ax.get_lines()[0].get_xdata().tolist() == [1, 2, 3]
    assert any("epoch 2" in t.get_text() for t in loss_ax.texts)
    assert any("best 0.500" in t.get_text() for t in acc_ax.texts)
    assert loss_ax.get_legend() is not None and acc_ax.get_legend() is None  # one series: no legend
    assert save_fig(fig, "curves", subdir="TV3", root=tmp_path).is_file()
