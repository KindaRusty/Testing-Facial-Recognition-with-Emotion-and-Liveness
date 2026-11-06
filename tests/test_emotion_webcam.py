"""Test suite for the webcam diagnostic probe and hard-class tester."""

import sys
from pathlib import Path
import numpy as np

from smartattend.emotion.inference import ema_smooth

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_ema_smoothing_properties():
    """Verify mathematical properties of EMA probability smoothing."""
    p0 = np.array([0.1, 0.1, 0.1, 0.4, 0.1, 0.1, 0.1], dtype=np.float32)
    smoothed = ema_smooth(None, p0, alpha=0.3)
    assert np.allclose(smoothed, p0)

    p_new = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    s = smoothed
    for _ in range(20):
        s = ema_smooth(s, p_new, alpha=0.3)
    assert np.isclose(s[3], 1.0, atol=1e-2)
    assert np.isclose(s.sum(), 1.0, atol=1e-3)


def test_emotion_webcam_probe_smoke(monkeypatch, tmp_path):
    """Verify test_emotion_webcam.py smoke test execution."""
    from scripts.test_emotion_webcam import main

    csv_path = tmp_path / "test_log.csv"
    monkeypatch.setattr("sys.argv", ["test_emotion_webcam.py", "--smoke-test", "--out_csv", str(csv_path)])
    main()
    assert csv_path.is_file()
