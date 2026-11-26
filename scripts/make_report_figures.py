"""Figures 1 and 4 of the group report, in the shared plot_style (issues #55, #68).

    python scripts/make_report_figures.py

Writes
- results/figures/fig1_pipeline.png             Figure 1, SmartAttend processing pipeline
- results/figures/fig4_emotion_confusion.png    Figure 4, ResNet-18 confusion matrix on FER-2013 test
- results/tables/emotion_confusion_resnet18.csv the counts behind Figure 4

The Figure 4 counts are those of the deployed ResNet-18 (weights/emotion/resnet18_best.pth) on the
7,178 FER-2013 test images, as printed by src/smartattend/emotion/evaluate.py. Each row sums to the
class size of the test set and the diagonal gives the 66.69 % accuracy of results/tables/emotion_results.csv;
both are asserted below.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smartattend.common.config import REPO_ROOT  # noqa: E402
from smartattend.common.plot_style import (  # noqa: E402
    PALETTE,
    TEXT,
    TEXT_SECONDARY,
    apply_style,
    plot_confusion,
    save_fig,
)

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
# rows = true class, columns = predicted class, order as LABELS
RESNET18_COUNTS = [
    [560, 29, 89, 25, 157, 28, 70],
    [20, 78, 2, 3, 3, 2, 3],
    [100, 22, 490, 17, 224, 89, 82],
    [40, 19, 35, 1458, 71, 66, 85],
    [121, 19, 131, 35, 738, 22, 181],
    [22, 6, 54, 22, 20, 695, 12],
    [86, 21, 64, 60, 209, 25, 768],
]
FER_TEST_CLASS_SIZES = [958, 111, 1024, 1774, 1247, 831, 1233]

GREY_FILL, GREY_EDGE = "#f1f0ec", "#8a8984"
RED = PALETTE[7]
GREEN = PALETTE[5]


def _tint(hex_colour: str, amount: float = 0.82) -> str:
    """Mix a palette colour with white (amount = share of white) for a light box fill."""
    rgb = np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)
    mixed = rgb + (255 - rgb) * amount
    return "#" + "".join(f"{int(round(v)):02x}" for v in mixed)


def _box(ax, x, y, w, h, title, body, edge, fill):
    ax.add_patch(
        FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                       linewidth=1.3, edgecolor=edge, facecolor=fill)
    )
    ax.text(x, y + h / 2 - 0.2, title, ha="center", va="top", fontsize=8, fontweight="bold", color=TEXT)
    ax.text(x, y + h / 2 - 0.62, body, ha="center", va="top", fontsize=6.6, color=TEXT_SECONDARY,
            linespacing=1.4)


def _arrow(ax, start, end, colour=TEXT_SECONDARY, label=None, label_xy=None, label_colour=None):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, linewidth=1.3,
                                 color=colour, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*label_xy, label, ha="center", va="center", fontsize=7.4, fontweight="bold",
                color=label_colour or colour,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))


def pipeline_figure():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 6.3)
    ax.axis("off")

    w, h = 2.3, 2.05
    xs = [1.25 + 2.72 * i for i in range(5)]
    top, bottom = 5.0, 1.1
    colours = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[6]]  # detection, liveness, recognition, emotion

    _box(ax, xs[0], top, w, h, "Webcam", "640×480 frames\nVideoThread", GREY_EDGE, GREY_FILL)
    _box(ax, xs[1], top, w, h, "Detection", "MediaPipe\neyes levelled\n+60 % margin\n112×112 RGB crop",
         colours[0], _tint(colours[0]))
    _box(ax, xs[2], top, w, h, "Liveness", "MobileNetV3-Small\nP(real), mean of\nlast 10 frames",
         colours[1], _tint(colours[1]))
    _box(ax, xs[3], top, w, h, "Recognition", "ResNet-18, 512-d\ncosine matching\nknown / Unknown",
         colours[2], _tint(colours[2]))
    _box(ax, xs[4], top, w, h, "Emotion", "ResNet-18\n7 classes\nevery 3rd frame\nEMA α = 0.5",
         colours[3], _tint(colours[3]))

    _box(ax, xs[2], bottom, w, h, "Spoof", "red box, no ID\nno emotion\nalert after 1.5 s", RED, _tint(RED, 0.86))
    _box(ax, xs[3], bottom, w, h, "GUI + SQLite", "boxes, side panel\ncheck-ins\nemotion log\nsecurity alerts",
         GREY_EDGE, GREY_FILL)
    _box(ax, xs[4], bottom, w, h, "Check-in rule", "per tracked face\n8 REAL frames\n5 of 8 ID votes\n30-min cooldown",
         TEXT_SECONDARY, "white")

    half = w / 2
    _arrow(ax, (xs[0] + half, top), (xs[1] - half, top))
    _arrow(ax, (xs[1] + half, top), (xs[2] - half, top))
    _arrow(ax, (xs[2] + half, top), (xs[3] - half, top), colour=GREEN)
    ax.text((xs[2] + xs[3]) / 2, top + 0.32, "REAL", ha="center", va="bottom", fontsize=7.2,
            fontweight="bold", color=GREEN)
    _arrow(ax, (xs[3] + half, top), (xs[4] - half, top))
    _arrow(ax, (xs[2], top - h / 2), (xs[2], bottom + h / 2), colour=RED, label="SPOOF: stop",
           label_xy=(xs[2], (top + bottom) / 2))
    _arrow(ax, (xs[4], top - h / 2), (xs[4], bottom + h / 2))
    _arrow(ax, (xs[4] - half, bottom), (xs[3] + half, bottom))
    _arrow(ax, (xs[2] + half, bottom), (xs[3] - half, bottom))
    return fig


def confusion_figure():
    counts = np.array(RESNET18_COUNTS)
    assert counts.sum(axis=1).tolist() == FER_TEST_CLASS_SIZES, "row sums must equal FER-2013 test class sizes"
    accuracy = np.trace(counts) / counts.sum()
    assert abs(accuracy - 0.6669) < 5e-5, accuracy  # results/tables/emotion_results.csv

    out_csv = REPO_ROOT / "results" / "tables" / "emotion_confusion_resnet18.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ predicted", *LABELS])
        for label, row in zip(LABELS, counts.tolist()):
            writer.writerow([label, *row])

    fig, _ = plot_confusion(counts, LABELS, normalize=True, title=None)
    fig.set_size_inches(4.6, 3.9)
    return fig, out_csv


def main() -> None:
    apply_style()
    print(save_fig(pipeline_figure(), "fig1_pipeline"))
    fig, out_csv = confusion_figure()
    print(save_fig(fig, "fig4_emotion_confusion"))
    print(out_csv)


if __name__ == "__main__":
    main()
