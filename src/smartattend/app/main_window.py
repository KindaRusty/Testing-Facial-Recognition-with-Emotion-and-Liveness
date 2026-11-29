"""Main window: video area, right-hand info panel, unknown-person banner and bottom buttons.

The window only draws; every result it shows arrives from VideoThread via signals.
Layout: docs/members/TV4_LEADER_INTEGRATION.md section 4.3.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from smartattend.common.config import DEFAULT_CONFIG

from .dialogs import RegisterDialog, SettingsDialog
from .overlay import BADGE_STYLES, EMOTION_ICON_SIZE, draw_faces, load_emotion_icons, match_text, separator
from .pipeline import FaceResult
from .registration import DwellTimer, RegistrationCapture, RegistrationSettings
from .video_thread import ProcessFn, VideoThread

logger = logging.getLogger(__name__)

BUTTON_NAMES = ("Register", "Add photos", "History", "Dashboard", "Export report", "Settings")
PANEL_WIDTH = 280
ALERT_THUMB_SIZE = 64
ALERT_STYLE = "background-color: #c62828; color: white;"


class MainWindow(QMainWindow):
    def __init__(self, cfg: dict[str, Any], process_frame: ProcessFn | None = None,
                 config_path: str | Path = DEFAULT_CONFIG):
        super().__init__()
        self.config_path = Path(config_path)  # Settings > Save writes recognition.threshold here
        # The gallery and database come with the Pipeline; a bare process function (tests) has none
        self.gallery = getattr(process_frame, "gallery", None)
        self.attendance_db = getattr(process_frame, "attendance_db", None)
        self.gallery_store = getattr(process_frame, "gallery_store", None)  # saves registrations (may be None)
        self.registration = RegistrationSettings.from_config(cfg)
        self.clock: Callable[[], float] = time.monotonic  # replaced in tests
        self._unknown_timer = DwellTimer(float(cfg["app"]["unknown_banner_seconds"]))
        self.register_dialog: RegisterDialog | None = None
        self._registration_capture: RegistrationCapture | None = None
        self.emotion_icons = load_emotion_icons()
        app_cfg = cfg["app"]
        self.alert_display_ms = int(float(app_cfg.get("alert_display_seconds", 8)) * 1000)
        self.work_start_time = str(app_cfg.get("work_start_time", "09:00"))
        self.setWindowTitle("SmartAttend")
        self.resize(1000, 640)
        self._build_ui()

        self.video_thread = VideoThread(cfg["app"]["camera_index"], process_frame, parent=self)
        self.video_thread.frame_ready.connect(self.on_frame)
        self.video_thread.error.connect(self.on_error)
        self.video_thread.status.connect(self.video_label.setText)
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
        self.alert_panel = self._build_alert_panel()

        bottom = QHBoxLayout()
        self.buttons: dict[str, QPushButton] = {}
        handlers = {
            "Register": self.open_register_dialog,
            "Add photos": self.open_add_photos_dialog,
            "History": self.open_history_dialog,
            "Dashboard": self.open_dashboard_dialog,
            "Export report": self.open_export_dialog,
            "Settings": self.open_settings_dialog,
        }
        for name in BUTTON_NAMES:
            button = self.buttons[name] = QPushButton(name)
            if name in handlers:
                button.clicked.connect(handlers[name])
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
        root.addWidget(self.alert_panel)
        root.addWidget(self.banner)
        root.addLayout(bottom)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)
        self.statusBar()  # create it now so the layout does not jump on the first message

    def _build_alert_panel(self) -> QFrame:
        """Red security alert under the video (#53): snapshot thumbnail, message, Dismiss. Hidden by default."""
        panel = QFrame()
        panel.setStyleSheet(ALERT_STYLE)
        self.alert_thumb = QLabel()
        self.alert_thumb.setFixedSize(ALERT_THUMB_SIZE, ALERT_THUMB_SIZE)
        self.alert_text = QLabel("")
        self.alert_text.setStyleSheet(f"{ALERT_STYLE} font-weight: bold; font-size: 14px;")
        self.alert_text.setWordWrap(True)
        dismiss = QPushButton("Dismiss")
        dismiss.setStyleSheet("background-color: white; color: #c62828; padding: 4px 10px;")
        dismiss.clicked.connect(self.hide_alert)
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.addWidget(self.alert_thumb)
        layout.addWidget(self.alert_text, stretch=1)
        layout.addWidget(dismiss)
        self._alert_timer = QTimer(self)
        self._alert_timer.setSingleShot(True)
        self._alert_timer.timeout.connect(self.hide_alert)
        panel.hide()
        return panel

    def show_alert(self, face: FaceResult) -> None:
        alert = face.alert
        when = f"{alert.timestamp:%H:%M:%S}"
        if alert.event_type == "spoof_attempt":
            text = f"⛔ Spoof attempt blocked at {when} (event #{alert.visitor_key}) - photo or screen detected"
        else:
            seen = "new visitor" if alert.new_visitor else "seen before"
            text = f"⚠ Unknown visitor #{alert.visitor_key} at {when} ({seen}) - not a registered employee"
        self.alert_text.setText(text)
        if face.face is not None:
            rgb = np.ascontiguousarray(face.face)
            image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
            self.alert_thumb.setPixmap(QPixmap.fromImage(image).scaled(
                ALERT_THUMB_SIZE, ALERT_THUMB_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.alert_thumb.clear()
        self.alert_panel.show()
        QApplication.beep()
        self._alert_timer.start(self.alert_display_ms)

    def hide_alert(self) -> None:
        self._alert_timer.stop()
        self.alert_panel.hide()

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
        alerted = [r for r in results if r.alert is not None]
        if alerted:
            self.show_alert(alerted[0])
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
                score = match_text(face)  # "0.63 ≥ 0.60" once the pipeline sets the threshold
                if face.status == "known":
                    id_text = f"ID: {face.employee_id}  ({score or f'{face.match_score:.2f}'})"
                elif face.visitor_key is not None:  # clustered stranger (#53)
                    name = f"{face.name} - visitor #{face.visitor_key}"
                if face.status == "unknown" and face.closest is not None:  # webcam test reads this score (#22)
                    id_text = f"Closest: {score or f'{face.closest[0]} ({face.closest[1]:.2f})'}"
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

    def open_register_dialog(self, existing: tuple[str, str] | None = None) -> None:
        if self.gallery is None:
            self.statusBar().showMessage("Register: no face gallery attached to the pipeline", 3000)
            return
        if self.register_dialog is not None:
            self.register_dialog.raise_()
            return
        dialog = RegisterDialog(self.registration.samples, lambda code: code in self.gallery, parent=self,
                                existing=existing if isinstance(existing, tuple) else None)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.capture_requested.connect(self._start_registration)
        dialog.capture_cancelled.connect(self.video_thread.cancel_registration)
        dialog.finished.connect(self._on_register_dialog_closed)
        self.register_dialog = dialog
        self.banner.hide()
        dialog.open()  # window-modal but non-blocking: the video keeps running behind it

    def open_add_photos_dialog(self) -> None:
        """Add photos to a registered person, e.g. in a dark room where their score is too low."""
        if self.gallery is None or len(self.gallery) == 0:
            self.statusBar().showMessage("Add photos: register the person first", 4000)
            return
        person = self.choose_person(self.gallery.employees())
        if person is not None:
            self.open_register_dialog(existing=person)

    def choose_person(self, employees: dict[str, str]) -> tuple[str, str] | None:
        """Pick (employee_id, name) from the registered people (patched in tests)."""
        labels = {f"{name} ({code})": (code, name) for code, name in sorted(employees.items(), key=lambda kv: kv[1])}
        label, ok = QInputDialog.getItem(self, "Add photos", "Add photos to:", list(labels), 0, False)
        return labels[label] if ok and label in labels else None

    def _start_registration(self, _code: str, _name: str) -> None:
        self._registration_capture = self.video_thread.start_registration(self.registration)

    def _on_register_dialog_closed(self, _result: int) -> None:
        self.video_thread.cancel_registration()
        self._registration_capture = None
        self.register_dialog = None
        self._unknown_timer.reset()

    def _on_registration_progress(self, capture: RegistrationCapture, accepted: int, needed: int, hint: str) -> None:
        if capture is self._registration_capture and self.register_dialog is not None:
            self.register_dialog.set_progress(accepted, needed, hint)

    def _on_registration_failed(self, capture: RegistrationCapture, message: str) -> None:
        if capture is self._registration_capture and self.register_dialog is not None:
            self._registration_capture = None
            self.register_dialog.capture_failed(message)

    def _on_registration_done(self, capture: RegistrationCapture) -> None:
        dialog = self.register_dialog
        if dialog is None or capture is not self._registration_capture:
            return
        self._registration_capture = None
        embeddings = [sample.embedding for sample in capture.samples]
        dialog.show_photos([sample.photo_rgb for sample in capture.samples])
        if dialog.existing is not None:
            self._finish_add_photos(dialog, embeddings)
            return
        dialog.set_progress(len(embeddings), self.registration.samples, "Checking for duplicates...")
        duplicate = self.gallery.find_duplicate(embeddings)
        if duplicate is not None:
            label = f"{self.gallery.name_of(duplicate)} ({duplicate})"
            confirmed = self.confirm_duplicate(label)
            if self.register_dialog is not dialog:
                return
            if not confirmed:
                dialog.capture_failed(f"Not registered: possibly already registered as {label}.")
                return
        # The ID cannot be taken here: the dialog checked it and locks the form while capturing
        self.gallery.enroll(dialog.employee_id, dialog.full_name, embeddings)
        message = f"Registered {dialog.full_name} ({dialog.employee_id})"
        if self.gallery_store is not None:
            try:
                self.gallery_store.save(dialog.employee_id, dialog.full_name, embeddings)
            except Exception as exc:  # noqa: BLE001 - recognised for this session even if saving fails
                logger.exception("Could not save the registration of %s", dialog.employee_id)
                message += f" - NOT saved for next time ({type(exc).__name__}: {exc})"
        self.statusBar().showMessage(message, 8000)
        dialog.registration_saved(message)

    def _finish_add_photos(self, dialog: RegisterDialog, embeddings: list) -> None:
        """Add the new photos only if they look most like the chosen person.

        Otherwise anybody could add their own face to a colleague's profile and check in as them.
        The new photos may score below the threshold (that is why they are added), so the test is
        "this person ranks first", not "this person is accepted".
        """
        code, name = dialog.existing
        ranked = self.gallery.rank(np.mean(np.stack(embeddings), axis=0))
        if ranked and ranked[0][1] != code:
            dialog.capture_failed(f"Not added: these photos look more like {ranked[0][2]} ({ranked[0][1]}) "
                                  f"than {name}.")
            return
        total = self.gallery.add_samples(code, embeddings)
        message = f"Added {len(embeddings)} photos to {name} ({code}), {total} in total"
        if self.gallery_store is not None:
            try:
                self.gallery_store.save(code, name, self.gallery.samples_of(code))
            except Exception as exc:  # noqa: BLE001 - used for this session even if saving fails
                logger.exception("Could not save the added photos of %s", code)
                message += f" - NOT saved for next time ({type(exc).__name__}: {exc})"
        self.statusBar().showMessage(message, 8000)
        dialog.registration_saved(message)

    def confirm_duplicate(self, label: str) -> bool:
        """Ask whether to register anyway when the face already matches someone (patched in tests)."""
        answer = QMessageBox.question(self.register_dialog or self, "Possible duplicate",
                                      f"This face is possibly already registered as {label}.\nRegister anyway?",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return answer == QMessageBox.Yes

    # ---- History and Excel report (#53) -------------------------------------------------

    def _name_of(self, employee_id: str) -> str | None:
        return self.gallery.name_of(employee_id) if self.gallery is not None else None

    def open_settings_dialog(self) -> None:
        if self.gallery is None:
            self.statusBar().showMessage("Settings: no face gallery attached to the pipeline", 3000)
            return
        SettingsDialog(self.gallery, self.config_path, parent=self).exec_()

    def open_history_dialog(self) -> None:
        from .history import HistoryDialog

        if self.attendance_db is None:
            self.statusBar().showMessage("History: no attendance database attached to the pipeline", 3000)
            return
        HistoryDialog(self.attendance_db, self._name_of, parent=self).exec_()

    def open_export_dialog(self) -> None:
        from .history import ExportReportDialog

        if self.attendance_db is None:
            self.statusBar().showMessage("Export report: no attendance database attached to the pipeline", 3000)
            return
        employees = self.gallery.employees if self.gallery is not None else dict
        ExportReportDialog(self.attendance_db, employees, self.work_start_time, parent=self).exec_()

    def open_dashboard_dialog(self) -> None:
        from .dashboard import DashboardDialog

        dialog = DashboardDialog(self.attendance_db, parent=self)
        dialog.exec_()

    def closeEvent(self, event) -> None:
        if self.register_dialog is not None:
            self.register_dialog.reject()
        self.video_thread.stop()
        super().closeEvent(event)
