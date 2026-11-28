"""Focused tests for scripts/check_report_numbers.py.

Run from the repository root with:
    pytest -q tests/test_check_report_numbers_script.py
"""

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_report_numbers.py"
SPEC = importlib.util.spec_from_file_location("check_report_numbers", SCRIPT)
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

check = module.check
number = module.number
operating_point = module.operating_point
row = module.row


def test_number_handles_missing_and_blank_values():
    assert number({}, "auc") is None
    assert number({"auc": ""}, "auc") is None
    assert number({"auc": "0.963"}, "auc") == 0.963


def test_row_returns_last_matching_row():
    rows = [
        {"model": "triplet", "metric": "cosine", "auc": "0.9"},
        {"model": "triplet", "metric": "cosine", "auc": "0.95"},
    ]
    assert row(rows, "triplet", "cosine")["auc"] == "0.95"
    assert row(rows, "missing", "cosine") is None


def test_operating_point_matches_threshold_as_number():
    rows = [
        {"model": "other", "threshold": "0.5"},
        {"model": "triplet_v4_mask", "threshold": "0.500000", "tpr": "0.2183"},
    ]
    assert operating_point(rows, 0.5)["tpr"] == "0.2183"
    assert operating_point(rows, 0.335) is None


def test_check_reports_missing_value(capsys):
    assert check("masked EER", 0.096, None, 3) is False
    assert "no value in the files" in capsys.readouterr().out
