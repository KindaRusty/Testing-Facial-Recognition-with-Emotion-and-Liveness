"""Check that the numbers quoted in the team report match the result files (issue #16, Member 1).

Run from the repo root:
    python scripts/check_report_numbers.py

# TEAMMATE NOTE:
# 1. Run this command from the repository root after updating report result files.
# 2. The checker reads results/tables/TV1 and, when available, results/tables.
# 3. Put webcam scores in results/webcam_test/attempts_log.csv (or create it) before final verification.
# 4. Run: python scripts/check_report_numbers.py
# 5. OK means the report number matches; MISMATCH means the claim needs updating.
# 6. NOT FOUND or "no value in the files" means the required source file/value is missing.

Reads results/tables/TV1/recognition_auc.csv, recognition_auc_all_runs.csv, masked_auc.csv,
recognition_operating_points.csv and results/webcam_test/attempts_log.csv (each one is optional) and prints
OK or MISMATCH next to every number the report states. A missing file is reported, not guessed.
Edit the CLAIMS below if the report text changes.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

TV1 = Path("results/tables/TV1")
FALLBACK = Path("results/tables")
WEBCAM = Path("results/webcam_test/attempts_log.csv")
PAIRS, N_PAIRS = "verification_pairs_val.txt", "8805"


def read(name: str) -> list[dict] | None:
    for folder in (TV1, FALLBACK):
        path = folder / name
        if path.is_file():
            print(f"  using {path}")
            with open(path, newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f))
    print(f"  NOT FOUND: {name} (looked in {TV1} and {FALLBACK})")
    return None


def row(rows, model, metric):
    hits = [r for r in rows if r.get("model") == model and r.get("metric") == metric]
    return hits[-1] if hits else None


def number(values: dict[str, str], key: str) -> float | None:
    value = (values.get(key) or "").strip()
    return float(value) if value else None


def check(label: str, claimed: float, actual: float | None, decimals: int) -> bool:
    if actual is None:
        print(f"  ?        {label}: report says {claimed}, no value in the files")
        return False
    ok = round(actual, decimals) == round(claimed, decimals)
    print(f"  {'OK      ' if ok else 'MISMATCH'} {label}: report {claimed}  file {actual:.5f}")
    return ok


def main() -> int:
    bad = 0

    print("\n[1] recognition_auc.csv (final table) and recognition_auc_all_runs.csv")
    final, allruns = read("recognition_auc.csv"), read("recognition_auc_all_runs.csv")
    if final:
        m = row(final, "triplet_v4_mask", "cosine")
        if m is None:
            print("  MISMATCH no triplet_v4_mask cosine row in the final table")
            bad += 1
        else:
            for key, want in (("pairs_file", PAIRS), ("n_pairs", N_PAIRS), ("weights", "triplet_v4_mask_best.pth")):
                actual = m.get(key)
                ok = actual == want
                print(f"  {'OK      ' if ok else 'MISMATCH'} {key}: {actual}")
                bad += not ok
            g = lambda k: number(m, k)
            for label, claimed, actual, d in (
                ("Table 3 AUC v4+mask", 0.963, g("auc"), 3),
                ("Table 3 EER v4+mask", 0.096, g("eer"), 3),
                ("Table 3 TPR@FPR1% v4+mask", 0.600, g("tpr_at_fpr1"), 3),
                ("3.2 threshold at FPR 1 %", 0.335, g("thr_fpr1"), 3),
                ("3.2 EER point (cosine)", 0.167, g("thr_eer"), 3),
                ("3.2 / 4.1 genuine pairs accepted at FPR 1 %", 0.60, g("tpr_at_fpr1"), 2),
            ):
                bad += not check(label, claimed, actual, d)
        for model, label, claimed_auc, claimed_eer in (
            ("softmax", "Softmax", 0.951, 0.108), ("arcface_v1", "ArcFace", 0.934, 0.139),
        ):
            r = row(final, model, "cosine")
            if r:
                bad += not check(f"4.1 {label} AUC", claimed_auc, number(r, "auc"), 3)
                bad += not check(f"4.1 {label} EER", claimed_eer, number(r, "eer"), 3)
    if allruns:
        v4 = row(allruns, "triplet_v4", "cosine")
        if v4:
            bad += not check("4.1 Triplet v4 AUC", 0.965, number(v4, "auc"), 3)
            bad += not check("4.1 Triplet v4 EER", 0.091, number(v4, "eer"), 3)
        for model, label, claimed in (("arcface_v1", "ArcFace", 0.678), ("triplet_v4_mask", "v4+mask", 0.881)):
            r = row(allruns, model, "euclidean_raw")
            bad += not check(
                f"4.1 un-normalised Euclidean AUC {label}",
                claimed,
                number(r, "auc") if r else None,
                3,
            )

    print("\n[2] masked_auc.csv")
    masked = read("masked_auc.csv")
    if masked:
        by = {r["model"]: r for r in masked}
        for model, cond, claimed in (
            ("triplet_v4_best", "one_masked", 0.887), ("triplet_v4_best", "both_masked", 0.872),
            ("triplet_v4_mask_best", "no_mask", 0.963), ("triplet_v4_mask_best", "one_masked", 0.937),
            ("triplet_v4_mask_best", "both_masked", 0.921),
        ):
            bad += not check(f"4.1 {model} {cond}", claimed, number(by[model], cond) if model in by else None, 3)
    else:
        bad += 1

    print("\n[3] recognition_operating_points.csv (print only: compare by eye with 'TPR 21.8 %, FPR 0.11 % at 0.50')")
    ops = read("recognition_operating_points.csv")
    for r in ops or []:
        if "v4_mask" in str(r.values()):
            print("  ", {k: v for k, v in r.items() if v != ""})

    print("\n[4] webcam attempts_log.csv: wrong-person share")
    if WEBCAM.is_file():
        with open(WEBCAM, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        n = len(rows)
        if n:
            for t, claimed in ((0.335, 0.35), (0.50, 0.325)):
                wrong = sum(
                    float(r.get("best_score", "") or 0) >= t
                    and r.get("best_match") != r.get("member")
                    for r in rows
                ) / n
                bad += not check(f"4.1 wrong-person at {t} ({n} attempts)", claimed, wrong, 3)
        else:
            print("  MISMATCH webcam attempts_log.csv has no attempts")
            bad += 1
    else:
        print(f"  NOT FOUND: {WEBCAM}. The '35 %' and '32.5 %' in 4.1 have no source file until it is committed")
        print("  (ask your teammate first: it holds their scores). Without it, delete the two numbers.")
        bad += 1

    print(f"\n{'All numbers match.' if not bad else f'{bad} number(s) need attention.'}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)