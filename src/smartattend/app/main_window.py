"""Main window: video area, right-hand info panel, unknown-person banner and bottom buttons.

The window only draws; every result it shows arrives from VideoThread via signals.
Layout: docs/members/TV4_LEADER_INTEGRATION.md section 4.3.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .dialogs import RegisterDialog
from .pipeline import FaceResult
from .video_thread import ProcessFn, RegistrationSettings, VideoThread

BUTTON_NAMES = ("Register", "History", "Dashboard", "Export report", "Settings")
PANEL_WIDTH = 280
# Box colour per FaceResult.status (section 4.3): green employee, yellow unknown, red SPOOF
BOX_COLOURS = {"known": QColor(76, 175, 80), "unknown": QColor(255, 193, 7), "spoof": QColor(244, 67, 54)}
CAPTION_HEIGHT = 20
# A missed detection for a frame or two must not restart the 2-second banner timer
UNKNOWN_GRACE_SECONDS = 0.5


class DwellTimer:
    """Becomes true once a condition has held for `hold_s` seconds. Pure Python, no Qt.

    Gaps shorter than `grace_s` (detector flicker) do not restart the timer.
    """

    def __init__(self, hold_s: float, grace_s: float = UNKNOWN_GRACE_SECONDS):
        self.hold_s = hold_s
        self.grace_s = grace_s
        self._since: float | None = None
        self._last_active = 0.0

    def update(self, active: bool, now: float) -> bool:
        if active:
            if self._since is None:
                self._since = now
            self._last_active = now
        elif self._since is not None and now - self._last_active > self.grace_s:
            self._since = None
        return self._since is not None and now - self._since >= self.hold_s

    def reset(self) -> None:
        self._since = None


class MainWindow(QMainWindow):
    def __init__(self, cfg: dict[str, Any], process_frame: ProcessFn | None = None):
        super().__init__()
        self.cfg = cfg
        # The gallery comes with the Pipeline; a bare process function (tests) has none
        self.gallery = getattr(process_frame, "gallery", None)
        self.attendance_db = getattr(process_frame, "attendance_db", None)
        self.registration = RegistrationSettings.from_config(cfg)
        self.clock: Callable[[], float] = time.monotonic  # replaced in tests
        self._unknown_timer = DwellTimer(float(cfg["app"]["unknown_banner_seconds"]))
        self.register_dialog: RegisterDialog | None = None
        self.setWindowTitle("SmartAttend")
        self.resize(1000, 640)
        self._build_ui()

        self.video_thread = VideoThread(cfg["app"]["camera_index"], process_frame, parent=self)
        self.video_thread.frame_ready.connect(self.on_frame)
        self.video_thread.error.connect(self.on_error)
        self.video_thread.registration_progress.connect(self._on_registration_progress)
        self.video_thread.registration_done.connect(self._on_registration_done)
        self.video_thread.registration_failed.connect(self._on_registration_failed)
        self._loader_warnings: list[str] = list(getattr(process_frame, "warnings", []))
        self.refresh_today()
        self.refresh_warnings()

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

        # Model-loading problems (e.g. a module running on its dummy), visible for the whole session
        self.model_warning = QLabel("")
        self.model_warning.setWordWrap(True)
        self.model_warning.setStyleSheet("background-color: #ffcdd2; color: #b71c1c; padding: 6px;")
        self.model_warning.hide()

        self.banner = QLabel("Unknown person - click [Register]")
        self.banner.setStyleSheet("background-color: #ffd54f; padding: 6px; font-weight: bold;")
        self.banner.hide()

        bottom = QHBoxLayout()
        self.buttons: dict[str, QPushButton] = {}
        for name in BUTTON_NAMES:
            button = QPushButton(name)
            if name == "Register":
                button.clicked.connect(self.open_register_dialog)
            else:
                button.clicked.connect(lambda _checked, n=name: self._not_implemented(n))
            bottom.addWidget(button)
            self.buttons[name] = button
        bottom.addStretch()
        self.fps_label = QLabel("FPS --")
        bottom.addWidget(self.fps_label)

        root = QVBoxLayout()
        root.addWidget(self.model_warning)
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
        if any(r.new_checkin for r in results):
            self.refresh_today()
        # Banner only after an unmatched REAL face has stayed >= unknown_banner_seconds (section 4.4),
        # and not while the registration dialog is already open
        unknown_ready = self._unknown_timer.update(any(r.status == "unknown" for r in results), self.clock())
        self.banner.setVisible(unknown_ready and self.register_dialog is None)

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
            self.status_label.setText("")
            return
        if face.checked_in_at is not None:
            self.status_label.setText(f"\u2705 Checked in at {face.checked_in_at:%H:%M}")
        else:
            self.status_label.setText("")
        self.name_label.setText(face.name)
        if face.status == "known":
            self.id_label.setText(f"ID: {face.employee_id}  ({face.match_score:.2f})")
        elif face.closest_name is not None:
            # Below the threshold (or too close to a second person): show who and how close, to tune the threshold
            self.id_label.setText(f"Closest: {face.closest_name}  ({face.match_score:.2f})")
        else:
            self.id_label.setText("")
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
        self.status_label.setText("")

    def show_model_warnings(self, warnings: list[str]) -> None:
        self.model_warning.setText("\n".join(f"\u26a0 {w}" for w in warnings))
        self.model_warning.setVisible(bool(warnings))

    def refresh_warnings(self) -> None:
        """Model-loader warnings plus the gallery's, which clear once stale people register again."""
        self.show_model_warnings(self._loader_warnings + list(getattr(self.gallery, "warnings", [])))

    def refresh_today(self) -> None:
        """Reload today's check-ins (newest first) from the attendance database."""
        if self.attendance_db is None:
            return
        rows = self.attendance_db.today_list()
        name_of = getattr(self.gallery, "name_of", None)
        self.today_list.clear()
        for ts, employee_id in rows:
            name = (name_of(employee_id) if name_of else None) or employee_id
            self.today_list.addItem(f"{ts:%H:%M}  {name}")
        self.today_label.setText(f"Today ({len(rows)}):")

    def on_error(self, message: str) -> None:
        self.video_label.setText(message)
        self.statusBar().showMessage(message)

    # ---- Registration (issue #47) -------------------------------------------------------

    def open_register_dialog(self) -> None:
        if self.gallery is None:
            self.statusBar().showMessage("Register: no face gallery attached to the pipeline", 3000)
            return
        if self.register_dialog is not None:
            self.register_dialog.raise_()
            return
        dialog = RegisterDialog(self.registration.samples, lambda code: code in self.gallery, parent=self)
        dialog.capture_requested.connect(lambda _code, _name: self.video_thread.start_registration(self.registration))
        dialog.capture_cancelled.connect(self.video_thread.cancel_registration)
        dialog.finished.connect(self._on_register_dialog_closed)
        self.register_dialog = dialog
        self.banner.hide()
        dialog.open()  # window-modal but non-blocking: the video keeps running behind it

    def _on_register_dialog_closed(self, _result: int) -> None:
        self.video_thread.cancel_registration()
        self.register_dialog = None
        self._unknown_timer.reset()

    def _on_registration_progress(self, accepted: int, needed: int, hint: str) -> None:
        if self.register_dialog is not None:
            self.register_dialog.set_progress(accepted, needed, hint)

    def _on_registration_failed(self, message: str) -> None:
        if self.register_dialog is not None:
            self.register_dialog.capture_failed(message)

    def _on_registration_done(self, embeddings: list) -> None:
        dialog = self.register_dialog
        if dialog is None:  # dialog closed while the last sample was in flight
            return
        dialog.set_progress(len(embeddings), self.registration.samples, "Checking for duplicates...")
        duplicate = self.gallery.find_duplicate(embeddings)
        if duplicate is not None:
            name = getattr(self.gallery, "name_of", lambda _code: None)(duplicate)
            label = f"{name} ({duplicate})" if name else duplicate
            if not self.confirm_duplicate(label):
                dialog.capture_failed(f"Not registered: possibly already registered as {label}.")
                return
        try:
            self.gallery.enroll(dialog.employee_id, dialog.full_name, embeddings)
        except ValueError as exc:  # e.g. the ID was taken while the photos were being captured
            dialog.capture_failed(str(exc))
            return
        self.statusBar().showMessage(f"Registered {dialog.full_name} ({dialog.employee_id})", 5000)
        self.refresh_warnings()
        dialog.accept()

    def confirm_duplicate(self, label: str) -> bool:
        """Ask whether to register anyway when the face already matches someone (patched in tests)."""
        answer = QMessageBox.question(
            self,
            "Possible duplicate",
            f"This face is possibly already registered as {label}.\nRegister anyway?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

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
