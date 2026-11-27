"""Drawing helpers for the main window: face boxes with captions, panel badges, emotion icons, separators."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QFrame

from smartattend.common.interfaces import EMOTION_LABELS

from .pipeline import FaceResult

# Box colour per FaceResult.status (TV4 plan section 4.3): green employee, yellow unknown, red SPOOF
BOX_COLOURS = {"known": QColor(76, 175, 80), "unknown": QColor(255, 193, 7), "spoof": QColor(244, 67, 54)}
CAPTION_HEIGHT = 20
CAPTION_PADDING = 4

# Liveness badge in the side panel (issue #50). Darker shades of the box colours, so the
# white text stays readable (contrast >= 4.5:1); the text says REAL/SPOOF too, not only the colour.
_BADGE = "border-radius: 10px; padding: 3px 10px; font-weight: bold;"
BADGE_STYLES = {
    "real": f"background-color: #2e7d32; color: white; {_BADGE}",
    "spoof": f"background-color: #c62828; color: white; {_BADGE}",
    "none": f"background-color: #e0e0e0; color: #424242; {_BADGE}",
}
EMOTION_ICON_DIR = Path(__file__).parent / "assets" / "emotions"  # Twemoji, CC-BY 4.0 (README)
EMOTION_ICON_SIZE = 36


def score_vs_threshold(score: float, threshold: float) -> str:
    """'0.63 ≥ 0.60' or '0.52 < 0.60': the match score next to the threshold it was compared with."""
    return f"{score:.2f} {'≥' if score >= threshold else '<'} {threshold:.2f}"


def match_text(face: FaceResult) -> str:
    """Score vs threshold of a REAL face, '' when the pipeline did not set a threshold.

    Known face: its own score ('0.63 ≥ 0.60'). Unknown face: the nearest registered person, who
    was rejected ('Kien 0.52 < 0.60'), so the operator sees how close a stranger came.
    """
    if face.threshold is None or face.status == "spoof":
        return ""
    if face.status == "known" and face.match_score is not None:
        return score_vs_threshold(face.match_score, face.threshold)
    if face.closest is not None:
        return f"{face.closest[0]} {score_vs_threshold(face.closest[1], face.threshold)}"
    return ""


def caption(face: FaceResult) -> str:
    """'Name | emotion | REAL | confidence' above the box, e.g. 'Kien | neutral | REAL | 0.71'.

    Confidence is the match score of a recognised face; a stranger has none (the side panel still
    shows the closest person and the threshold). SPOOF faces skip recognition and emotion.
    """
    if face.status == "spoof":
        return "SPOOF"
    name = face.name
    if face.status == "unknown" and face.visitor_key is not None:  # clustered stranger (#53)
        name = f"Visitor #{face.visitor_key}"
    parts = [name]
    if face.emotion:
        parts.append(face.emotion.label)
    parts.append("REAL")
    if face.status == "known" and face.match_score is not None:
        parts.append(f"{face.match_score:.2f}")
    return " | ".join(parts)


def draw_faces(image: QImage, results: list[FaceResult]) -> None:
    """Draw a coloured box and a caption bar for each face, in place on `image`."""
    painter = QPainter(image)
    try:
        for face in results:
            colour = BOX_COLOURS[face.status]
            x, y, w, h = face.box
            painter.setPen(QPen(colour, 3))
            painter.drawRect(x, y, w, h)
            # Caption above the box, or inside it when the face touches the top edge
            # The bar is as wide as its text, so "Name | emotion | REAL | confidence" is never cut off
            text = caption(face)
            width = max(w, painter.fontMetrics().horizontalAdvance(text) + 2 * CAPTION_PADDING)
            bar = QRect(x, y - CAPTION_HEIGHT if y >= CAPTION_HEIGHT else y, width, CAPTION_HEIGHT)
            painter.fillRect(bar, colour)
            painter.setPen(Qt.black)
            painter.drawText(bar.adjusted(CAPTION_PADDING, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, text)
    finally:
        painter.end()


def load_emotion_icons(size: int = EMOTION_ICON_SIZE, folder: Path = EMOTION_ICON_DIR) -> dict[str, QPixmap]:
    """{label: icon} for every emotion whose <label>.png exists; a missing icon just shows no picture."""
    icons = {}
    for label in EMOTION_LABELS:
        pixmap = QPixmap(str(folder / f"{label}.png"))
        if not pixmap.isNull():
            icons[label] = pixmap.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return icons


def separator() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line
