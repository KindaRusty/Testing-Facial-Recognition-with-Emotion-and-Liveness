"""Drawing helpers for the main window: face boxes with captions, and panel separators."""

from __future__ import annotations

from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen
from PyQt5.QtWidgets import QFrame

from .pipeline import FaceResult

# Box colour per FaceResult.status (TV4 plan section 4.3): green employee, yellow unknown, red SPOOF
BOX_COLOURS = {"known": QColor(76, 175, 80), "unknown": QColor(255, 193, 7), "spoof": QColor(244, 67, 54)}
CAPTION_HEIGHT = 20


def caption(face: FaceResult) -> str:
    if face.status == "spoof":
        return "SPOOF"
    return f"{face.name} | REAL | {face.emotion.label}" if face.emotion else f"{face.name} | REAL"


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
            bar = QRect(x, y - CAPTION_HEIGHT if y >= CAPTION_HEIGHT else y, max(w, 160), CAPTION_HEIGHT)
            painter.fillRect(bar, colour)
            painter.setPen(Qt.black)
            painter.drawText(bar.adjusted(4, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, caption(face))
    finally:
        painter.end()


def separator() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line
