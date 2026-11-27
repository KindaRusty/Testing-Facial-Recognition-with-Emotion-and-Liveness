"""An exception in a Qt slot must not close the app (PyQt5 >= 5.5 aborts without a custom excepthook)."""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("PyQt5")

SCRIPT = textwrap.dedent("""
    import sys
    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication
    if sys.argv[1] == "hook":
        from smartattend.app.main import install_excepthook
        install_excepthook()
    app = QApplication(sys.argv)
    def bad():
        raise TypeError("boom in a slot")
    QTimer.singleShot(0, bad)
    QTimer.singleShot(200, lambda: (print("STILL ALIVE", flush=True), app.quit()))
    app.exec_()
""")


def run(mode):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    return subprocess.run([sys.executable, "-c", SCRIPT, mode], capture_output=True, text=True, env=env, timeout=60)


def test_without_the_hook_a_slot_error_kills_the_app():
    result = run("none")
    assert "STILL ALIVE" not in result.stdout  # the reason the hook exists


def test_with_the_hook_the_app_keeps_running_and_logs_the_error():
    result = run("hook")
    assert result.returncode == 0
    assert "STILL ALIVE" in result.stdout
    assert "boom in a slot" in result.stderr  # logged with its traceback


def test_the_hook_reports_on_the_status_bar():
    from smartattend.app import main

    shown = []

    class Bar:
        def showMessage(self, text, ms):
            shown.append(text)

    class Window:
        def statusBar(self):
            return Bar()

    old = sys.excepthook
    try:
        main.install_excepthook(lambda: Window())
        sys.excepthook(ValueError, ValueError("bad value"), None)
    finally:
        sys.excepthook = old
    assert shown and "ValueError: bad value" in shown[0]
