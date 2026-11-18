"""Main window: video area, right-hand info panel, unknown-person banner and bottom buttons.

The window only draws; every result it shows arrives from VideoThread via signals.
Layout: docs/members/TV4_LEADER_INTEGRATION.md section 4.3.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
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
from .overlay import BADGE_STYLES, EMOTION_ICON_SIZE, draw_faces, load_emotion_icons, separator
from .pipeline import FaceResult
from .registration import DwellTimer, RegistrationSettings
from .video_thread import ProcessFn, VideoThread

BUTTON_NAMES = ("Register", "History", "Dashboard", "Export report", "Settings")
PANEL_WIDTH = 280


class MainWindow(QMainWindow):
    def __init__(self, cfg: dict[str, Any], process_frame: ProcessFn | None = None):
        super().__init__()
        # The gallery and database come with the Pipeline; a bare process function (tests) has none
        self.gallery = getattr(process_frame, "gallery", None)
        self.attendance_db = getattr(process_frame, "attendance_db", None)
        self.registration = RegistrationSettings.from_config(cfg)
        self.clock: Callable[[], float] = time.monotonic  # replaced in tests
        self._unknown_timer = DwellTimer(float(cfg["app"]["unknown_banner_seconds"]))
        self.register_dialog: RegisterDialog | None = None
        self.emotion_icons = load_emotion_icons()
        self.setWindowTitle("SmartAttend")
        self.resize(1000, 640)
        self._build_ui()

        self.video_thread = VideoThread(cfg["app"]["camera_index"], process_frame, parent=self)
        self.video_thread.frame_ready.connect(self.on_frame)
        self.video_thread.error.connect(self.on_error)
        self.video_thread.registration_progress.connect(self._on_registration_progress)
        self.video_thread.registration_done.connect(self._on_registration_done)
        self.video_thread.registration_failed.connect(self._on_registration_failed)
        self.refresh_today()
        # Model-loading problems (e.g. a module running on its dummy), visible for the whole session
        warnings = getattr(process_frame, "warnings", [])
        self.model_warning.setText("\n".join(f"⚠ {w}" for w in warnings))
        self.model_warning.setVisible(bool(warnings))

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
            button = self.buttons[name] = QPushButton(name)
            if name == "Register":
                button.clicked.connect(self.open_register_dialog)
            elif name == "Dashboard":
                button.clicked.connect(self.open_dashboard_dialog)
            else:
                button.clicked.connect(
                    lambda _checked, n=name: self.statusBar().showMessage(f"{n}: not implemented yet", 3000)
                )
            bottom.addWidget(button)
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
        self.statusBar()  # create it now so the layout does not jump on the first message

    def _build_panel(self) -> QFrame:
        panel = QFrame()
        panel.setFrameShape(QFrame.StyledPanel)
        panel.setFixedWidth(PANEL_WIDTH)
        layout = QVBoxLayout(panel)

        self.name_label = QLabel("No face")
        self.name_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.id_label = QLabel("")
        # REAL/SPOOF badge (issue #50): green REAL, red SPOOF, grey when there is no face
        self.liveness_label = QLabel("Liveness: --")
        self.liveness_label.setStyleSheet(BADGE_STYLES["none"])
        # Emotion icon (assets/emotions, from Bui Tien Hung) next to its label
        self.emotion_icon = QLabel()
        self.emotion_icon.setFixedSize(EMOTION_ICON_SIZE, EMOTION_ICON_SIZE)
        self.emotion_label = QLabel("Emotion: --")
        emotion_row = QHBoxLayout()
        emotion_row.addWidget(self.emotion_icon)
        emotion_row.addWidget(self.emotion_label, stretch=1)
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("font-weight: bold; color: #2e7d32;")
        self.today_label = QLabel("Today (0):")
        self.today_list = QListWidget()

        for widget in (self.name_label, self.id_label, separator()):
            layout.addWidget(widget)
        layout.addWidget(self.liveness_label, alignment=Qt.AlignLeft)
        layout.addWidget(separator())
        layout.addLayout(emotion_row)
        for widget in (separator(), self.status_label, self.today_label):
            layout.addWidget(widget)
        layout.addWidget(self.today_list, stretch=1)
        return panel

    def start(self) -> None:
        self.video_thread.start()

    def on_frame(self, image: QImage, results: list[FaceResult], fps: float) -> None:
        if results:
            draw_faces(image, results)  # boxes are in frame pixels, so draw before scaling
        self._show_face(results[0] if results else None)  # detector sorts by confidence: show the most confident
        if any(r.new_checkin for r in results):
            self.refresh_today()
        # Banner only after an unmatched REAL face has stayed >= unknown_banner_seconds (section 4.4),
        # and not while the registration dialog is open. A "Face unclear" crop is not a stranger.
        stranger = any(r.status == "unknown" and not r.unclear for r in results)
        unknown_ready = self._unknown_timer.update(stranger, self.clock())
        self.banner.setVisible(unknown_ready and self.register_dialog is None)

        pixmap = QPixmap.fromImage(image).scaled(self.video_label.size(), Qt.KeepAspectRatio,
                                                 Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)
        self.fps_label.setText(f"FPS {fps:.1f}")

    def _show_face(self, face: FaceResult | None) -> None:
        """Fill the right-hand panel for one face, or reset it when there is none."""
        name, id_text, liveness, emotion, status = "No face", "", "Liveness: --", "Emotion: --", ""
        badge, icon_label = "none", None
        if face is not None:
            live = face.liveness
            badge = "real" if live.is_real else "spoof"
            liveness = f"{badge.upper()} ({live.score:.2f})"
            if face.status == "spoof":
                name = "SPOOF - not recognised"
            else:
                name = face.name
                if face.status == "known":
                    id_text = f"ID: {face.employee_id}  ({face.match_score:.2f})"
                elif face.closest is not None:  # lets the webcam test read a stranger's score (#22)
                    id_text = f"Closest: {face.closest[0]} ({face.closest[1]:.2f})"
                if face.emotion is not None:
                    icon_label = face.emotion.label
                    emotion = f"{icon_label.capitalize()} ({float(face.emotion.probs.max()):.2f})"
                if face.checked_in_at is not None:
                    status = f"✅ Checked in at {face.checked_in_at:%H:%M}"
        for label, text in ((self.name_label, name), (self.id_label, id_text), (self.liveness_label, liveness),
                            (self.emotion_label, emotion), (self.status_label, status)):
            label.setText(text)
        self.liveness_label.setStyleSheet(BADGE_STYLES[badge])
        icon = self.emotion_icons.get(icon_label)
        if icon is None:
            self.emotion_icon.clear()
        else:
            self.emotion_icon.setPixmap(icon)

    def refresh_today(self) -> None:
        """Reload today's check-ins (newest first) from the attendance database."""
        if self.attendance_db is None:
            return
        rows = self.attendance_db.today_list()
        self.today_list.clear()
        for ts, employee_id in rows:
            self.today_list.addItem(f"{ts:%H:%M}  {self.gallery.name_of(employee_id) or employee_id}")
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
            label = f"{self.gallery.name_of(duplicate)} ({duplicate})"
            if not self.confirm_duplicate(label):
                dialog.capture_failed(f"Not registered: possibly already registered as {label}.")
                return
        # The ID cannot be taken here: the dialog checked it and locks the form while capturing
        self.gallery.enroll(dialog.employee_id, dialog.full_name, embeddings)
        self.statusBar().showMessage(f"Registered {dialog.full_name} ({dialog.employee_id})", 5000)
        dialog.accept()

    def confirm_duplicate(self, label: str) -> bool:
        """Ask whether to register anyway when the face already matches someone (patched in tests)."""
        answer = QMessageBox.question(self, "Possible duplicate",
                                      f"This face is possibly already registered as {label}.\nRegister anyway?",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return answer == QMessageBox.Yes

    def open_dashboard_dialog(self) -> None:
        from .dashboard import DashboardDialog

        dialog = DashboardDialog(self.attendance_db, parent=self)
        dialog.exec_()

    def closeEvent(self, event) -> None:
        self.video_thread.stop()
        super().closeEvent(event)
