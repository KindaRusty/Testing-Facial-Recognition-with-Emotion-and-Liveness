"""Check that the numbers quoted in the team report match the result files (issue #16, Member 1).

Run from the repo root:
    python scripts/check_report_numbers.py

# TEAMMATE NOTE:
# 1. Run this command from the repository root after updating report result files.
# 2. It checks the report checklist: verification metrics, ROC image, operating points, and webcam log.
# 3. Masked AUC is optional; add results/tables/masked_auc.csv only if reporting that experiment.
# 4. Put webcam scores in results/webcam_test/attempts_log.csv before final verification.
# 5. Run: python scripts/check_report_numbers.py
# 6. OK means the report number matches; TODO means a required checklist item is unfinished.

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
ROC_FIGURE = Path("results/figures/TV1/roc_recognition.png")
PAIRS, N_PAIRS = "verification_pairs_val.txt", "8805"


def read(name: str, optional: bool = False) -> list[dict] | None:
    for folder in (TV1, FALLBACK):
        path = folder / name
        if path.is_file():
            print(f"  using {path}")
            with open(path, newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f))
    status = "OPTIONAL NOT FOUND" if optional else "NOT FOUND"
    print(f"  {status}: {name} (looked in {TV1} and {FALLBACK})")
    return None


def row(rows, model, metric):
    hits = [r for r in rows if r.get("model") == model and r.get("metric") == metric]
    return hits[-1] if hits else None


def number(values: dict[str, str], key: str) -> float | None:
    value = (values.get(key) or "").strip()
    return float(value) if value else None


def operating_point(rows: list[dict], threshold: float) -> dict | None:
    for r in rows:
        value = number(r, "threshold")
        if r.get("model") == "triplet_v4_mask" and value is not None and abs(value - threshold) < 1e-8:
            return r
    return None


def webcam_rates(rows: list[dict], threshold: float) -> dict[str, float] | None:
    if not rows:
        return None
    score_columns = [key for key in rows[0] if key.startswith("score_")]
    if len(score_columns) < 2:
        return None

    correct = wrong = rejected = unknown = 0
    for r in rows:
        score = float(r["best_score"])
        accepted = score >= threshold
        if accepted and r["best_match"] == r["member"]:
            correct += 1
        elif accepted:
            wrong += 1
        else:
            rejected += 1

        own_column = f"score_{r['member']}"
        other_scores = [float(r[key]) for key in score_columns if key != own_column]
        if not other_scores:
            return None
        unknown += max(other_scores) >= threshold

    n = len(rows)
    return {
        "correct": correct / n,
        "wrong": wrong / n,
        "rejected": rejected / n,
        "unknown": unknown / n,
    }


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
                ("3.2 threshold at EER", 0.16652, g("thr_eer"), 5),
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
        r = row(allruns, "arcface_v1", "euclidean_raw")
        bad += not check(
            "4.1 un-normalised Euclidean AUC ArcFace",
            0.678,
            number(r, "auc") if r else None,
            3,
        )

    print("\n[2] masked_auc.csv")
    masked = read("masked_auc.csv", optional=True)
    if masked:
        by = {r["model"]: r for r in masked}
        for model, cond, claimed in (
            ("triplet_v4_best", "one_masked", 0.887), ("triplet_v4_best", "both_masked", 0.872),
            ("triplet_v4_mask_best", "no_mask", 0.963), ("triplet_v4_mask_best", "one_masked", 0.937),
            ("triplet_v4_mask_best", "both_masked", 0.921),
        ):
            bad += not check(f"4.1 {model} {cond}", claimed, number(by[model], cond) if model in by else None, 3)
    else:
        print("  Skipping optional mask-improvement checks.")

    print("\n[3] recognition_operating_points.csv (TPR/FPR at both report thresholds)")
    ops = read("recognition_operating_points.csv")
    for threshold, tpr_claim, fpr_claim, tpr_decimals, fpr_decimals in (
        (0.335, 0.600, 0.010, 3, 3),
        (0.50, 0.218, 0.0011, 3, 4),
    ):
        point = operating_point(ops or [], threshold)
        if point is None:
            print(f"  TODO    no v4+mask operating point at threshold {threshold}")
            bad += 1
        else:
            bad += not check(
                f"TPR at threshold {threshold}", tpr_claim, number(point, "tpr"), tpr_decimals
            )
            bad += not check(
                f"FPR at threshold {threshold}", fpr_claim, number(point, "fpr"), fpr_decimals
            )

    print("\n[4] Figure 3 ROC image")
    if ROC_FIGURE.is_file():
        print(
            f"  FOUND   {ROC_FIGURE}; visually confirm it shows Softmax, Triplet v4, "
            "ArcFace, and Triplet v4 + mask (not the older Triplet v3 figure), "
            "and matches the image embedded in the report"
        )
    else:
        print(f"  TODO    missing {ROC_FIGURE}")
        bad += 1

    print("\n[5] webcam attempts_log.csv: match/reject/leave-one-out rates")
    if WEBCAM.is_file():
        with open(WEBCAM, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        n = len(rows)
        if n:
            for threshold, claimed in (
                (0.33507, {"correct": 0.60, "wrong": 0.35, "rejected": 0.05, "unknown": 0.95}),
                (0.50, {"correct": 0.575, "wrong": 0.325, "rejected": 0.10, "unknown": 0.85}),
                (0.80, {"correct": 0.10, "wrong": 0.0, "rejected": 0.90, "unknown": 0.0}),
            ):
                rates = webcam_rates(rows, threshold)
                if rates is None:
                    print(f"  TODO    cannot calculate all webcam rates at {threshold}: score columns are missing")
                    bad += 1
                    continue
                for metric, want in claimed.items():
                    bad += not check(
                        f"webcam {metric} at {threshold} ({n} attempts)",
                        want,
                        rates[metric],
                        3,
                    )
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