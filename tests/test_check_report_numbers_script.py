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
webcam_rates = module.webcam_rates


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


def test_webcam_rates_include_leave_one_out_acceptance():
    rows = [
        {"member": "hung", "best_match": "hung", "best_score": "0.8000",
         "score_hung": "0.8000", "score_teammate": "0.7000"},
        {"member": "teammate", "best_match": "hung", "best_score": "0.6000",
         "score_hung": "0.6000", "score_teammate": "0.4000"},
    ]
    assert webcam_rates(rows, 0.5) == {
        "correct": 0.5, "wrong": 0.5, "rejected": 0.0, "unknown": 1.0,
    }


def test_check_reports_missing_value(capsys):
    assert check("masked EER", 0.096, None, 3) is False
    assert "no value in the files" in capsys.readouterr().out
