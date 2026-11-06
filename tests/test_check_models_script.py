"""scripts/check_models.py (issue #51): runs on any laptop, with or without weights or torch."""

import subprocess
import sys

from smartattend.common.config import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "check_models.py"


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), "--runs", "2", *args], capture_output=True, text=True,
                          cwd=REPO_ROOT, timeout=300)


def test_check_models_lists_every_module_with_its_status():
    result = run()
    assert result.returncode == 0, result.stderr
    for module in ("Liveness", "Recognition", "Emotion"):
        line = next(line for line in result.stdout.splitlines() if line.startswith(module))
        assert " REAL " in line or " DUMMY " in line
    assert "Total for one face" in result.stdout


def test_check_models_strict_fails_while_a_module_is_a_dummy():
    result = run("--strict")
    if "DUMMY" in result.stdout:  # e.g. no liveness weights yet
        assert result.returncode == 1 and "Still on a DUMMY" in result.stdout
    else:
        assert result.returncode == 0
