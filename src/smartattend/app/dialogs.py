"""Registration dialog (issue #47, TV4 plan section 4.4).

The dialog only collects the name / employee ID and shows capture progress. The capture
itself runs in VideoThread, and the duplicate check + enroll are done by MainWindow,
which owns the gallery (InMemoryGallery today, Hung's FaceDatabase later).
"""

from __future__ import annotations

from typing import Callable

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

HINT_START = "Look at the camera, then turn your head slightly left/right"


class RegisterDialog(QDialog):
    """Full name + Employee ID form with a 0/N photo progress bar.

    Flow: [Start capture] validates the form and emits capture_requested; the window then
    feeds set_progress() until it calls accept() (success) or capture_failed() (retry).
    Closing the dialog while capturing emits capture_cancelled.
    """

    capture_requested = pyqtSignal(str, str)  # employee_id, name
    capture_cancelled = pyqtSignal()

    def __init__(self, n_samples: int, is_taken: Callable[[str], bool], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Register new person")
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

        self.start_button = QPushButton("Start capture")
        self.start_button.setDefault(True)
        self.start_button.clicked.connect(self._on_start)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.cancel_button)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.error_label)
        layout.addWidget(self.hint_label)
        layout.addWidget(self.progress)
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
        if self.is_taken(self.employee_id):
            return f"Employee ID {self.employee_id} is already registered."
        return None

    def _on_start(self) -> None:
        error = self.validate()
        if error is not None:
            self.error_label.setText(error)
            return
        self.error_label.setText("")
        self._set_capturing(True)
        self.set_progress(0, self.n_samples, HINT_START)
        self.capture_requested.emit(self.employee_id, self.full_name)

    def set_progress(self, accepted: int, needed: int, hint: str) -> None:
        self.progress.setValue(min(accepted, needed))
        self.hint_label.setText(hint)

    def capture_failed(self, message: str) -> None:
        """Show why the capture stopped and let the user edit the form and try again."""
        self._set_capturing(False)
        self.progress.setValue(0)
        self.hint_label.setText("")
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
