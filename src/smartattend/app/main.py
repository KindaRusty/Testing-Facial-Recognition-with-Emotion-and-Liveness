"""Entry point of the SmartAttend app.

Usage:  python -m smartattend.app.main [--camera 1] [--config configs/config.yaml]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from PyQt5.QtWidgets import QApplication

from smartattend.common.config import DEFAULT_CONFIG, load_config

from .main_window import MainWindow
from .pipeline import build_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="SmartAttend attendance system")
    parser.add_argument("--camera", type=int, help="camera index, overrides app.camera_index in the config")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path to config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    # Paths resolve from the installed package: if this is another clone's folder, run `pip install -e .` here
    logging.getLogger(__name__).info("Config: %s", Path(args.config).resolve())
    if args.camera is not None:
        cfg["app"]["camera_index"] = args.camera

    pipeline = build_pipeline(cfg)
    app = QApplication(sys.argv)
    window = MainWindow(cfg, pipeline)
    window.show()
    window.start()
    exit_code = app.exec_()
    pipeline.close()  # the window has already stopped the video thread in closeEvent
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
