"""Entry point of the SmartAttend app.

Usage:  python -m smartattend.app.main [--camera 1] [--config configs/config.yaml]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

# ---------------------------------------------------------------------------
# Windows: PyQt5 modifies the process DLL search flags / runtime state upon import,
# which causes a subsequent ``import torch`` to fail with:
#   OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed
#   Error loading ".../c10.dll" or one of its dependencies.
# Importing torch before PyQt5 ensures PyTorch's C++ runtimes and DLLs (c10, OpenMP, etc.)
# are initialized cleanly. If torch is not installed, pass silently so dummy mode works.
# See: https://github.com/pytorch/pytorch/issues/83688
try:
    import torch  # noqa: F401
except ImportError:
    pass
# ---------------------------------------------------------------------------

from PyQt5.QtWidgets import QApplication

from smartattend.common.config import DEFAULT_CONFIG, load_config

from .main_window import MainWindow
from .pipeline import build_pipeline

logger = logging.getLogger(__name__)


def install_excepthook(get_window=lambda: None) -> None:
    """Log an unhandled exception and keep the app running.

    PyQt5 >= 5.5 aborts the whole process (no traceback) when a slot raises and sys.excepthook
    is the default one, so one bug in a button handler or in on_frame would close the window
    in the middle of a demo. With this hook the error goes to the log and the status bar instead.
    """

    def hook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logger.error("Unhandled error, the app keeps running", exc_info=(exc_type, exc, tb))
        window = get_window()
        if window is not None:
            try:
                window.statusBar().showMessage(f"Error: {exc_type.__name__}: {exc} (details in the terminal)", 10000)
            except Exception:  # noqa: BLE001 - never raise from the hook itself
                pass

    sys.excepthook = hook


def main() -> None:
    parser = argparse.ArgumentParser(description="SmartAttend attendance system")
    parser.add_argument("--camera", type=int, help="camera index, overrides app.camera_index in the config")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path to config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    if args.camera is not None:
        cfg["app"]["camera_index"] = args.camera

    window = None
    install_excepthook(lambda: window)
    pipeline = build_pipeline(cfg)
    app = QApplication(sys.argv)
    window = MainWindow(cfg, pipeline, config_path=args.config)
    window.show()
    window.start()
    exit_code = app.exec_()
    pipeline.close()  # the window has already stopped the video thread in closeEvent
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
