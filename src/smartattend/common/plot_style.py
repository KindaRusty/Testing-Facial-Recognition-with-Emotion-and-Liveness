"""Shared figure style for every report figure (issue #49, TV4 plan section 4.8).

Usage (any notebook or script):

    from smartattend.common.plot_style import apply_style, plot_roc, save_fig

    apply_style()                                   # once, before the first figure
    fig, ax = plot_roc({"Softmax": (fpr, tpr), "ArcFace": (fpr2, tpr2)})
    save_fig(fig, "roc_recognition", subdir="TV1")  # -> results/figures/TV1/roc_recognition.png

Rules baked in so figures from four people look like one report:
- one categorical colour order (PALETTE), assigned in order and never cycled: the same
  model keeps the same colour as long as it is passed in the same position;
- one y-axis per plot: put loss and accuracy on two axes, never a twin axis;
- a legend whenever there are 2+ series (some palette colours are light, so colour is
  never the only way to tell series apart);
- PNG at 300 dpi, tight bounding box, white background for print.

The module does not choose a matplotlib backend; tests and scripts use "Agg".
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from smartattend.common.config import REPO_ROOT

# Categorical order, validated for colour-vision deficiency on adjacent pairs
# (worst CVD dE 9.1, normal-vision dE 19.6). Slots 3, 4 and 5 are light on white,
# hence the always-on legend.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#d9d8d3"
REFERENCE_LINE = "#8a8984"  # chance diagonal and other non-data guides
# One-hue sequential ramp (blue 100 -> 700) for magnitudes such as confusion matrices
SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP_BLUE = LinearSegmentedColormap.from_list("smartattend_blue", ["#ffffff", *SEQUENTIAL_BLUE])

FIGURES_DIR = REPO_ROOT / "results" / "figures"
DPI = 300


def apply_style() -> None:
    """Set the shared rcParams. Call once per notebook/script, before creating figures."""
    if "smartattend_blue" not in plt.colormaps():  # must exist before rcParams can name it
        plt.colormaps.register(CMAP_BLUE)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "figure.facecolor": "white",
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT_SECONDARY,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "image.cmap": "smartattend_blue",
        }
    )


def save_fig(fig: Figure, name: str, subdir: str | None = None, root: str | Path | None = None) -> Path:
    """Save `fig` as <root>/<subdir>/<name>.png at 300 dpi and return the path.

    root defaults to results/figures; subdir is your folder, e.g. "TV1". Missing folders
    are created. A trailing ".png" in `name` is accepted.
    """
    out_dir = Path(root) if root is not None else FIGURES_DIR
    if subdir:
        out_dir = out_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{Path(name).stem if name.endswith('.png') else name}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    return out


def _new_axes(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.figure, ax
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def _check_series_count(n: int) -> None:
    if n > len(PALETTE):
        raise ValueError(
            f"{n} series but the palette has {len(PALETTE)} colours. Group the rest as 'Other' "
            "or split into several plots instead of reusing colours."
        )


def auc_trapezoid(fpr: Sequence[float], tpr: Sequence[float]) -> float:
    """Area under an ROC curve by the trapezoidal rule (fpr sorted ascending, as sklearn returns it)."""
    x, y = np.asarray(fpr, dtype=float), np.asarray(tpr, dtype=float)
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def plot_roc(
    curves: Mapping[str, tuple],
    ax: Axes | None = None,
    title: str | None = "ROC curve",
    operating_points: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[Figure, Axes]:
    """Draw one ROC curve per entry on a single square axes.

    curves: {label: (fpr, tpr)} or {label: (fpr, tpr, auc)}; the AUC is computed when not
        given and shown in the legend, e.g. "ArcFace (AUC = 0.953)".
    operating_points: optional {label: (fpr, tpr)} to mark the chosen threshold of a curve.
    """
    _check_series_count(len(curves))
    fig, ax = _new_axes(ax, (4.8, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color=REFERENCE_LINE, label="Chance")
    for colour, (label, curve) in zip(PALETTE, curves.items()):
        fpr, tpr = curve[0], curve[1]
        auc = curve[2] if len(curve) > 2 else auc_trapezoid(fpr, tpr)
        ax.plot(fpr, tpr, color=colour, label=f"{label} (AUC = {auc:.3f})")
        if operating_points and label in operating_points:
            x, y = operating_points[label]
            ax.plot(x, y, marker="o", markersize=8, color=colour, markeredgecolor="white",
                    markeredgewidth=2, linestyle="none")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    if title:
        ax.set_title(title)
    ax.legend(loc="lower right")
    return fig, ax


def plot_confusion(
    cm: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[str],
    normalize: bool = True,
    ax: Axes | None = None,
    title: str | None = "Confusion matrix",
    colorbar: bool = True,
) -> tuple[Figure, Axes]:
    """Heatmap of a confusion matrix (rows = true class, columns = predicted class).

    normalize=True divides each row by its total, so the diagonal is per-class recall;
    rows with no samples stay 0. Every cell is annotated.
    """
    matrix = np.asarray(cm, dtype=float)
    if matrix.shape != (len(labels), len(labels)):
        raise ValueError(f"cm has shape {matrix.shape} but there are {len(labels)} labels")
    if normalize:
        totals = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
    size = max(4.0, 0.7 * len(labels) + 1.5)
    fig, ax = _new_axes(ax, (size + 0.8, size))
    vmax = 1.0 if normalize else max(float(matrix.max()), 1.0)
    image = ax.imshow(matrix, cmap=CMAP_BLUE, vmin=0.0, vmax=vmax)
    ax.grid(False)
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks, labels, rotation=45, ha="right")
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = matrix[i, j]
            text = f"{value:.2f}" if normalize else f"{int(round(value))}"
            ink = "white" if value > 0.55 * vmax else TEXT
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color=ink)
    if colorbar:
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=TEXT_SECONDARY)
    if title:
        ax.set_title(title)
    return fig, ax


def plot_curves(
    history: Mapping[str, Sequence[float]],
    ax: Axes | None = None,
    xlabel: str = "Epoch",
    ylabel: str | None = None,
    title: str | None = None,
    best: str | None = None,
    best_mode: str = "max",
) -> tuple[Figure, Axes]:
    """Training curves on one y-axis, e.g. {"train loss": [...], "val loss": [...]}.

    Epochs are numbered from 1. Plot loss and accuracy on separate axes
    (fig, (a, b) = plt.subplots(1, 2); plot_curves(losses, ax=a); plot_curves(accs, ax=b)).
    best: name of a series whose best epoch gets a marker and a label
    (best_mode "max" for accuracy / AUC, "min" for loss).
    """
    _check_series_count(len(history))
    if best_mode not in ("max", "min"):
        raise ValueError("best_mode must be 'max' or 'min'")
    fig, ax = _new_axes(ax, (5.5, 3.6))
    for colour, (label, values) in zip(PALETTE, history.items()):
        y = np.asarray(values, dtype=float)
        x = np.arange(1, len(y) + 1)
        ax.plot(x, y, color=colour, label=label)
        if label == best and len(y):
            idx = int(np.nanargmax(y) if best_mode == "max" else np.nanargmin(y))
            ax.plot(x[idx], y[idx], marker="o", markersize=8, color=colour, markeredgecolor="white",
                    markeredgewidth=2, linestyle="none")
            ax.annotate(f"best {y[idx]:.3f} (epoch {x[idx]})", (x[idx], y[idx]), xytext=(6, 8),
                        textcoords="offset points", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.xaxis.get_major_locator().set_params(integer=True)
    if len(history) >= 2:
        ax.legend()
    return fig, ax
