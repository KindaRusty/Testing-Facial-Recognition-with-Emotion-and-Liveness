"""Registration and application settings dialogs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

HINT_START = "Look at the camera. Automatic capture is starting."


class RegisterDialog(QDialog):
    """Collect the person's details, show capture progress, and preview the accepted photos."""

    capture_requested = pyqtSignal(str, str)  # employee_id, name
    capture_cancelled = pyqtSignal()

    def __init__(self, n_samples: int, is_taken: Callable[[str], bool], parent=None,
                 existing: tuple[str, str] | None = None):
        """existing=(employee_id, name): "Add photos" mode for a registered person (form locked)."""
        super().__init__(parent)
        self.existing = existing
        self.setWindowTitle("Add photos" if existing else "Register new person")
        self.n_samples = n_samples
        self.is_taken = is_taken
        self.capturing = False

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. John Smith")
        self.id_edit = QLineEdit()
        self.id_edit.setPlaceholderText("e.g. EMP001")
        form = QFormLayout()
        form.addRow("Full name:", self.name_edit)
        form.addRow("Employee ID:", self.id_edit)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #c62828;")
        self.error_label.setWordWrap(True)
        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, n_samples)
        self.progress.setValue(0)
        self.progress.setFormat(f"%v/{n_samples} photos")
        self.photo_preview = QScrollArea()
        self.photo_preview.setWidgetResizable(True)
        self.photo_preview.hide()

        if existing is not None:
            self.id_edit.setText(existing[0])
            self.name_edit.setText(existing[1])
            self.name_edit.setReadOnly(True)
            self.id_edit.setReadOnly(True)

        self.start_button = QPushButton("Start auto capture")
        self.start_button.setDefault(True)
        self.start_button.clicked.connect(self._on_start)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.done_button = QPushButton("Done")
        self.done_button.clicked.connect(self.accept)
        self.done_button.hide()
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.done_button)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.error_label)
        layout.addWidget(self.hint_label)
        layout.addWidget(self.progress)
        layout.addWidget(self.photo_preview)
        layout.addLayout(buttons)

    @property
    def employee_id(self) -> str:
        return self.id_edit.text().strip()

    @property
    def full_name(self) -> str:
        return " ".join(self.name_edit.text().split())  # trim and collapse inner spaces

    def validate(self) -> str | None:
        """Return an error message, or None when the form can be submitted."""
        if not self.full_name:
            return "Please enter the full name."
        if not self.employee_id:
            return "Please enter the employee ID."
        if self.existing is None and self.is_taken(self.employee_id):
            return f"Employee ID {self.employee_id} is already registered."
        return None

    def _on_start(self) -> None:
        error = self.validate()
        if error is not None:
            self.error_label.setText(error)
            return
        self.error_label.setText("")
        self.photo_preview.hide()
        previous_photos = self.photo_preview.takeWidget()
        if previous_photos is not None:
            previous_photos.deleteLater()
        self.adjustSize()
        self._set_capturing(True)
        self.set_progress(0, self.n_samples, HINT_START)
        self.capture_requested.emit(self.employee_id, self.full_name)

    def set_progress(self, accepted: int, needed: int, hint: str) -> None:
        self.progress.setValue(min(accepted, needed))
        self.hint_label.setText(hint)

    def show_photos(self, photos: Sequence[np.ndarray]) -> None:
        """Display the accepted RGB face photos in capture order."""
        columns = 4
        thumbnail_size = 112
        spacing = 8
        content = QWidget()
        grid = QGridLayout(content)
        grid.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        grid.setContentsMargins(spacing, spacing, spacing, spacing)
        grid.setSpacing(spacing)
        for index, photo in enumerate(photos):
            height, width = photo.shape[:2]
            image = QImage(photo.data, width, height, photo.strides[0], QImage.Format_RGB888)
            thumbnail = QLabel()
            thumbnail.setAlignment(Qt.AlignCenter)
            thumbnail.setFixedSize(thumbnail_size, thumbnail_size)
            thumbnail.setAccessibleName(f"Photo {index + 1}")
            thumbnail.setPixmap(QPixmap.fromImage(image).scaled(
                thumbnail_size, thumbnail_size, Qt.KeepAspectRatio, Qt.SmoothTransformation,
            ))
            grid.addWidget(thumbnail, *divmod(index, columns))

        visible_rows = min(2, (len(photos) + columns - 1) // columns)
        self.photo_preview.setMinimumWidth(min(len(photos), columns) * (thumbnail_size + spacing) + 28)
        self.photo_preview.setFixedHeight(visible_rows * (thumbnail_size + spacing) + spacing + 4)
        self.photo_preview.setWidget(content)
        self.photo_preview.show()
        self.adjustSize()

    def registration_saved(self, message: str) -> None:
        self.capturing = False
        self.hint_label.setText(message)
        self.start_button.hide()
        self.cancel_button.hide()
        self.done_button.show()
        self.done_button.setDefault(True)
        self.done_button.setFocus()

    def capture_failed(self, message: str) -> None:
        """Show why the capture stopped and let the user edit the form and try again."""
        self._set_capturing(False)
        if self.photo_preview.isHidden():
            self.progress.setValue(0)
            self.hint_label.clear()
        else:
            self.hint_label.setText("Captured photos")
        self.error_label.setText(message)

    def _set_capturing(self, capturing: bool) -> None:
        self.capturing = capturing
        self.name_edit.setEnabled(not capturing)
        self.id_edit.setEnabled(not capturing)
        self.start_button.setEnabled(not capturing)

    def reject(self) -> None:
        if self.capturing:
            self.capturing = False
            self.capture_cancelled.emit()
        super().reject()


def write_recognition_threshold(config_path: str | Path, threshold: float, key: str = "threshold") -> None:
    """Replace the value of `recognition.<key>` in config.yaml, keeping every comment and line.

    Edits the text rather than dumping YAML, so the hand-written comments survive. Only the
    `<key>:` line inside the `recognition:` block is touched (liveness has a `threshold` too).
    key is "threshold" (plain cosine) or "norm_threshold" (AS-norm scoring).
    """
    path = Path(config_path)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    in_block = False
    for i, line in enumerate(lines):
        if re.match(r"^\S", line):  # a top-level key starts a new block
            in_block = line.startswith("recognition:")
            continue
        if not in_block:
            continue
        match = re.match(rf"^(\s+{re.escape(key)}:\s*)[-+0-9.eE]+", line)
        if match:
            lines[i] = f"{match.group(1)}{threshold:.2f}{line[match.end():]}"
            path.write_text("".join(lines), encoding="utf-8")
            return
        # a YAML formatter (e.g. Prettier) may move a long-commented value to the next line:
        #   threshold:
        #     0.50 # comment
        if re.match(rf"^\s+{re.escape(key)}:\s*$", line) and i + 1 < len(lines):
            value = re.match(r"^(\s+)[-+0-9.eE]+", lines[i + 1])
            if value:
                lines[i + 1] = f"{value.group(1)}{threshold:.2f}{lines[i + 1][value.end():]}"
                path.write_text("".join(lines), encoding="utf-8")
                return
    raise ValueError(f"No recognition.{key} line in {path}")


class SettingsDialog(QDialog):
    """Recognition threshold, applied to the gallery live so it can be tuned in front of the camera.

    Every face box shows "score ≥ threshold" (or "<"), so raising the value until a second person's
    box turns yellow while the registered person stays green finds a working threshold.
    [Save to config.yaml] keeps it for the next start; otherwise it lasts until the app closes.
    """

    def __init__(self, gallery, config_path: str | Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.gallery = gallery
        self.config_path = Path(config_path)
        self.original = gallery.threshold

        self.threshold_spin = QDoubleSpinBox()
        cosine = gallery.metric == "cosine"
        normalised = bool(getattr(gallery, "normalised", False))
        self.config_key = "norm_threshold" if normalised else "threshold"
        if normalised:  # AS-norm z scores: roughly -5 for strangers to 15+ for the same person
            self.threshold_spin.setRange(-10.0, 30.0)
        else:
            self.threshold_spin.setRange(0.0, 1.0 if cosine else 4.0)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(gallery.threshold)
        self.threshold_spin.valueChanged.connect(self.gallery.set_threshold)  # live: next frame uses it
        form = QFormLayout()
        unit = "AS-norm score" if normalised else gallery.metric
        form.addRow(f"Recognition threshold ({unit}):", self.threshold_spin)

        rule = "a face is accepted when score ≥ threshold" if cosine else "accepted when distance ≤ threshold"
        hint = f"Applied immediately; {rule}. Raise it if a stranger gets a green box."
        if len(gallery) == 1:
            hint += ("\nOnly 1 person is registered, so the margin check (best vs second-best person) "
                     "cannot help: the threshold alone separates them from everybody else.")
        self.hint_label = QLabel(hint)
        self.hint_label.setWordWrap(True)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)

        self.save_button = QPushButton("Save to config.yaml")
        self.save_button.clicked.connect(self.save)
        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(lambda: self.threshold_spin.setValue(self.original))
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        buttons.addWidget(self.reset_button)
        buttons.addStretch()
        buttons.addWidget(self.save_button)
        buttons.addWidget(close_button)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.hint_label)
        layout.addWidget(self.status_label)
        layout.addLayout(buttons)

    def save(self) -> None:
        value = self.threshold_spin.value()
        try:
            write_recognition_threshold(self.config_path, value, self.config_key)
        except (OSError, ValueError) as exc:
            self.status_label.setText(f"Not saved: {exc}")
            return
        self.status_label.setText(f"Saved recognition.{self.config_key} = {value:.2f} to {self.config_path.name}")
