"""Main window: video area, right-hand info panel, unknown-person banner and bottom buttons.

The window only draws; every result it shows arrives from VideoThread via signals.
Layout: docs/members/TV4_LEADER_INTEGRATION.md section 4.3.
"""

from __future__ import annotations

from typing import Any

from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .pipeline import FaceResult
from .video_thread import ProcessFn, VideoThread

BUTTON_NAMES = ("Register", "History", "Dashboard", "Export report", "Settings")
PANEL_WIDTH = 280
# Box colour per FaceResult.status (section 4.3): green employee, yellow unknown, red SPOOF
BOX_COLOURS = {"known": QColor(76, 175, 80), "unknown": QColor(255, 193, 7), "spoof": QColor(244, 67, 54)}
CAPTION_HEIGHT = 20


class MainWindow(QMainWindow):
    def __init__(self, cfg: dict[str, Any], process_frame: ProcessFn | None = None):
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("SmartAttend")
        self.resize(1000, 640)
        self._build_ui()

        self.video_thread = VideoThread(cfg["app"]["camera_index"], process_frame, parent=self)
        self.video_thread.frame_ready.connect(self.on_frame)
        self.video_thread.error.connect(self.on_error)

    def _build_ui(self) -> None:
        self.video_label = QLabel("Starting camera...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        # Ignored stops the label from growing to fit each new pixmap
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setStyleSheet("background-color: black; color: white;")

        top = QHBoxLayout()
        top.addWidget(self.video_label, stretch=1)
        top.addWidget(self._build_panel())

        self.banner = QLabel("Unknown person - click [Register]")
        self.banner.setStyleSheet("background-color: #ffd54f; padding: 6px; font-weight: bold;")
        self.banner.hide()

        bottom = QHBoxLayout()
        self.buttons: dict[str, QPushButton] = {}
        for name in BUTTON_NAMES:
            button = QPushButton(name)
            button.clicked.connect(lambda _checked, n=name: self._not_implemented(n))
            bottom.addWidget(button)
            self.buttons[name] = button
        bottom.addStretch()
        self.fps_label = QLabel("FPS --")
        bottom.addWidget(self.fps_label)

        root = QVBoxLayout()
        root.addLayout(top, stretch=1)
        root.addWidget(self.banner)
        root.addLayout(bottom)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)
        self.statusBar()

    def _build_panel(self) -> QFrame:
        panel = QFrame()
        panel.setFrameShape(QFrame.StyledPanel)
        panel.setFixedWidth(PANEL_WIDTH)
        layout = QVBoxLayout(panel)

        self.name_label = QLabel("No face")
        self.name_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.id_label = QLabel("")
        self.liveness_label = QLabel("Liveness: --")
        self.emotion_label = QLabel("Emotion: --")
        self.status_label = QLabel("")
        self.today_label = QLabel("Today (0):")
        self.today_list = QListWidget()

        for widget in (self.name_label, self.id_label, _separator(), self.liveness_label, _separator(),
                       self.emotion_label, _separator(), self.status_label, self.today_label):
            layout.addWidget(widget)
        layout.addWidget(self.today_list, stretch=1)
        return panel

    def start(self) -> None:
        self.video_thread.start()

    def on_frame(self, image: QImage, results: list[FaceResult], fps: float) -> None:
        if results:
            _draw_faces(image, results)  # boxes are in frame pixels, so draw before scaling
            self._update_panel(results[0])  # detector sorts by confidence: show the most confident face
        else:
            self._clear_panel()
        # Registration-flow timing (unknown for >= 2 s) comes with the tracker; for now show it at once
        self.banner.setVisible(any(r.status == "unknown" for r in results))

        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pixmap)
        self.fps_label.setText(f"FPS {fps:.1f}")

    def _update_panel(self, face: FaceResult) -> None:
        live = face.liveness
        self.liveness_label.setText(f"Liveness: {'REAL' if live.is_real else 'SPOOF'} ({live.score:.2f})")
        if face.status == "spoof":
            self.name_label.setText("SPOOF - not recognised")
            self.id_label.setText("")
            self.emotion_label.setText("Emotion: --")
            return
        self.name_label.setText(face.name)
        self.id_label.setText(f"ID: {face.employee_id}  ({face.match_score:.2f})" if face.status == "known" else "")
        if face.emotion is None:
            self.emotion_label.setText("Emotion: --")
        else:
            prob = float(face.emotion.probs.max())
            self.emotion_label.setText(f"Emotion: {face.emotion.label} ({prob:.2f})")

    def _clear_panel(self) -> None:
        self.name_label.setText("No face")
        self.id_label.setText("")
        self.liveness_label.setText("Liveness: --")
        self.emotion_label.setText("Emotion: --")

    def on_error(self, message: str) -> None:
        self.video_label.setText(message)
        self.statusBar().showMessage(message)

    def _not_implemented(self, name: str) -> None:
        self.statusBar().showMessage(f"{name}: not implemented yet", 3000)

    def closeEvent(self, event) -> None:
        self.video_thread.stop()
        super().closeEvent(event)


def _caption(face: FaceResult) -> str:
    if face.status == "spoof":
        return "SPOOF"
    emotion = f" | {face.emotion.label}" if face.emotion is not None else ""
    return f"{face.name} | REAL{emotion}"


def _draw_faces(image: QImage, results: list[FaceResult]) -> None:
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
            painter.drawText(bar.adjusted(4, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, _caption(face))
    finally:
        painter.end()


def _separator() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line
