"""Webcam threshold test (issue #22).

Three steps, so every member can run the first two on their own webcam and the
result files can be merged into one folder before analysing:

  enroll    capture a few enrolment shots   -> <out>/enroll/<code>.npz
  attempts  capture N recognition attempts  -> <out>/attempts/<code>.npz
  analyze   merge all members, sweep the threshold, write tables and a figure

Only embeddings are saved, never face images (same privacy rule as face_db.py).

Examples (run from the repository root):
    python scripts/webcam_threshold_test.py enroll   --code hung --weights weights/recognition/triplet_v4_mask_best.pth
    python scripts/webcam_threshold_test.py attempts --code hung --weights weights/recognition/triplet_v4_mask_best.pth
    python scripts/webcam_threshold_test.py analyze  --threshold 0.33507

How the three rates are measured
    correct match   : best template is the right person AND score >= threshold
    wrong person    : score >= threshold but the best template is someone else
    unknown accepted: leave-one-out. The attempt of member X is scored against the
                      templates of everybody EXCEPT X, as if X were not enrolled.
                      It counts if the best of those scores is still >= threshold.
Attempts where no face was detected are counted separately and are not in the rates.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

WINDOW = "SmartAttend webcam test"


# ---------------------------------------------------------------------- #
# Capture (needs a webcam, MediaPipe, torch)
# ---------------------------------------------------------------------- #
def _open_camera(index: int):
    import cv2

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {index}. Try --camera 1.")
    return cap


def _capture(args, target: int, title: str) -> tuple[np.ndarray, int]:
    """Show the webcam; every SPACE press embeds the largest face. Returns (embeddings, no_face_presses)."""
    import cv2

    from smartattend.common.interfaces import EMBEDDING_DIM
    from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector
    from smartattend.recognition.inference import TorchFaceEmbedder

    detector = MediaPipeFaceDetector.from_config()
    embedder = TorchFaceEmbedder(weights_path=args.weights, flip_tta=args.flip_tta)
    cap = _open_camera(args.camera)
    embs: list[np.ndarray] = []
    no_face = 0
    note = ""
    try:
        while len(embs) < target:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("The camera returned no frame.")
            faces = detector.detect(frame)
            face = max(faces, key=lambda f: f.box[2] * f.box[3]) if faces else None

            view = frame.copy()
            if face is not None:
                x, y, w, h = face.box
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 200, 0), 2)
                thumb = cv2.cvtColor(face.face, cv2.COLOR_RGB2BGR)  # what the embedder will see
                th, tw = thumb.shape[:2]
                view[0:th, view.shape[1] - tw:view.shape[1]] = thumb
            for row, text in enumerate([f"{title}: {len(embs)}/{target}",
                                        "SPACE capture | BACKSPACE undo | Q stop", note]):
                cv2.putText(view, text, (10, 25 + 28 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 8 and embs:
                embs.pop()
                note = "undid the last shot"
            elif key == 32:
                if face is None:
                    no_face += 1
                    note = "NO FACE detected - not counted, try again"
                else:
                    embs.append(embedder.embed(face.face))
                    note = f"captured {len(embs)}"
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
    stacked = np.stack(embs).astype(np.float32) if embs else np.zeros((0, EMBEDDING_DIM), np.float32)
    return stacked, no_face


def _save(args, folder: str, embs: np.ndarray, no_face: int) -> None:
    if len(embs) == 0:
        print("Nothing captured, nothing saved.")
        return
    path = Path(args.out) / folder / f"{args.code}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, embeddings=embs, no_face=no_face)
    print(f"Saved {len(embs)} embeddings ({no_face} no-face presses) -> {path}")


def cmd_enroll(args) -> None:
    embs, no_face = _capture(args, args.samples, f"ENROLL {args.code}")
    _save(args, "enroll", embs, no_face)


def cmd_attempts(args) -> None:
    embs, no_face = _capture(args, args.n, f"ATTEMPT {args.code}")
    _save(args, "attempts", embs, no_face)


# ---------------------------------------------------------------------- #
# Analysis (numpy only: runs anywhere, no webcam / torch / MediaPipe needed)
# ---------------------------------------------------------------------- #
def _load(folder: Path) -> dict[str, tuple[np.ndarray, int]]:
    out = {}
    for p in sorted(folder.glob("*.npz")):
        d = np.load(p)
        out[p.stem] = (d["embeddings"].astype(np.float32), int(d["no_face"]))
    return out


def _outcome(rows, codes: list[str], t: float) -> dict:
    correct = wrong = reject = unknown = 0
    for true, _, _, s in rows:
        j = int(np.argmax(s))
        if s[j] >= t:
            if codes[j] == true:
                correct += 1
            else:
                wrong += 1
        else:
            reject += 1
        if np.delete(s, codes.index(true)).max() >= t:  # leave-one-out: pretend `true` is not enrolled
            unknown += 1
    n = len(rows)
    return {"n": n, "correct": correct, "wrong": wrong, "reject": reject, "unknown": unknown,
            "correct_rate": correct / n, "wrong_rate": wrong / n,
            "false_reject_rate": reject / n, "unknown_accepted_rate": unknown / n}


def cmd_analyze(args) -> None:
    from smartattend.common.metrics import l2_normalize, similarity_score
    from smartattend.recognition.face_db import FaceDatabase

    out = Path(args.out)
    enrolled, attempts = _load(out / "enroll"), _load(out / "attempts")
    if len(enrolled) < 2:
        raise SystemExit(f"Need enrolments for at least 2 people in {out / 'enroll'} (the unknown test leaves one out).")
    if not attempts:
        raise SystemExit(f"No attempts found in {out / 'attempts'}.")

    # Build the templates with the real FaceDatabase so they are exactly what identify() uses.
    db = FaceDatabase(":memory:", metric="cosine", threshold=args.threshold)
    for code, (embs, _) in enrolled.items():
        db.enroll(code, code, list(embs))
    codes, templates = list(db._codes), db._templates

    rows = []  # (true_code, attempt_no, embedding, scores against every template)
    for true, (embs, _) in attempts.items():
        if true not in codes:
            print(f"Skipping attempts of {true!r}: no enrolment file for that person.")
            continue
        for i, e in enumerate(embs, 1):
            e = l2_normalize(e).astype(np.float32)
            s = np.asarray(similarity_score(templates, e[None, :], "cosine"), dtype=np.float64).reshape(-1)
            rows.append((true, i, e, s))
    if not rows:
        raise SystemExit("No usable attempts.")

    print(f"Enrolled: {codes}")
    print("Attempts used: " + ", ".join(f"{c}={sum(r[0] == c for r in rows)}" for c in codes))
    nf = {c: attempts[c][1] for c in attempts if c in codes}
    print(f"No-face presses (not in the rates): {nf}")

    # ---- per-attempt log ------------------------------------------------ #
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "attempts_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["member", "attempt", "best_match", "best_score"] + [f"score_{c}" for c in codes])
        for true, i, _, s in rows:
            j = int(np.argmax(s))
            w.writerow([true, i, codes[j], f"{s[j]:.4f}"] + [f"{v:.4f}" for v in s])

    # ---- score distributions ------------------------------------------- #
    genuine = np.array([s[codes.index(t)] for t, _, _, s in rows])
    impostor = np.array([np.delete(s, codes.index(t)).max() for t, _, _, s in rows])
    print("\nScore of the attempt against ...")
    print(f"  own template        min {genuine.min():.3f}  5th pct {np.percentile(genuine, 5):.3f}  "
          f"median {np.median(genuine):.3f}")
    print(f"  best OTHER template median {np.median(impostor):.3f}  95th pct {np.percentile(impostor, 95):.3f}  "
          f"max {impostor.max():.3f}")

    # ---- threshold sweep ------------------------------------------------ #
    sweep = []
    for t in np.round(np.arange(0.0, 0.801, 0.01), 2):
        sweep.append({"threshold": float(t), **_outcome(rows, codes, float(t))})
    keys = ["threshold", "correct_rate", "wrong_rate", "false_reject_rate", "unknown_accepted_rate"]
    with open(out / "threshold_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in sweep:
            w.writerow([f"{r[k]:.4f}" for k in keys])

    print(f"\n{'threshold':>9} {'correct':>8} {'wrong':>7} {'missed':>7} {'unknown accepted':>17}")
    for r in sweep:
        if round(r["threshold"] * 100) % 5 == 0 and 0.10 <= r["threshold"] <= 0.70:
            print(f"{r['threshold']:>9.2f} {r['correct_rate']:>8.1%} {r['wrong_rate']:>7.1%} "
                  f"{r['false_reject_rate']:>7.1%} {r['unknown_accepted_rate']:>17.1%}")

    ok = [r for r in sweep if r["wrong_rate"] + r["unknown_accepted_rate"] <= args.max_far]
    best = ok[0] if ok else None  # lowest threshold that is safe enough = highest correct rate
    if best:
        print(f"\nLowest threshold with wrong + unknown-accepted <= {args.max_far:.1%}: {best['threshold']:.2f} "
              f"(correct {best['correct_rate']:.1%}, missed {best['false_reject_rate']:.1%})")
        print(f"With only {len(rows)} attempts, {1 / len(rows):.1%} is one event, so this really means 'zero bad accepts'.")
    else:
        print(f"\nNo threshold up to 0.80 keeps wrong + unknown-accepted <= {args.max_far:.1%}.")

    # ---- cross-check against the real identify() ----------------------- #
    c = w_ = r_ = 0
    for true, _, e, _ in rows:
        code, _score = db.identify(e)
        if code is None:
            r_ += 1
        elif code == true:
            c += 1
        else:
            w_ += 1
    off = _outcome(rows, codes, args.threshold)
    same = (c, w_, r_) == (off["correct"], off["wrong"], off["reject"])
    print(f"\nFaceDatabase.identify at {args.threshold}: correct {c}, wrong {w_}, rejected {r_}  "
          f"-> {'matches' if same else 'DOES NOT MATCH'} the offline calculation")

    # ---- figure --------------------------------------------------------- #
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = [r["threshold"] for r in sweep]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for key, label in [("correct_rate", "correct match"), ("wrong_rate", "wrong person"),
                           ("false_reject_rate", "missed (rejected)"),
                           ("unknown_accepted_rate", "unknown accepted")]:
            ax.plot(xs, [r[key] for r in sweep], label=label)
        ax.axvline(args.threshold, color="grey", linestyle="--", label=f"dataset threshold {args.threshold}")
        if best:
            ax.axvline(best["threshold"], color="black", linestyle=":", label=f"webcam pick {best['threshold']:.2f}")
        ax.set_xlabel("cosine threshold")
        ax.set_ylabel("rate over attempts")
        ax.set_title(f"Webcam test: {len(rows)} attempts, {len(codes)} people")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "webcam_threshold_sweep.png", dpi=150)
        print(f"Figure -> {out / 'webcam_threshold_sweep.png'}")
    except ImportError:
        print("matplotlib not installed: skipped the figure.")
    print(f"Tables -> {out / 'threshold_sweep.csv'}, {out / 'attempts_log.csv'}")


# ---------------------------------------------------------------------- #
def main() -> None:
    from smartattend.common.config import load_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, capture: bool) -> None:
        sp.add_argument("--out", default="results/webcam_test", help="folder shared by all members")
        if capture:
            sp.add_argument("--code", required=True, help="employee code of the person in front of the camera")
            sp.add_argument("--weights", required=True, help="embedder .pth (the .json must sit next to it)")
            sp.add_argument("--camera", type=int, default=0)
            sp.add_argument("--flip-tta", action="store_true", help="must match the deployed setting")

    e = sub.add_parser("enroll", help="capture enrolment shots")
    common(e, True)
    e.add_argument("--samples", type=int, default=5)
    e.set_defaults(func=cmd_enroll)

    a = sub.add_parser("attempts", help="capture recognition attempts")
    common(a, True)
    a.add_argument("--n", type=int, default=20)
    a.set_defaults(func=cmd_attempts)

    z = sub.add_parser("analyze", help="merge everyone and sweep the threshold")
    common(z, False)
    default_threshold = load_config()["recognition"]["threshold"]
    z.add_argument(
        "--threshold",
        type=float,
        default=default_threshold,
        help=f"dataset threshold to compare against (default: {default_threshold} from config.yaml)",
    )
    z.add_argument("--max-far", type=float, default=0.01, help="allowed wrong + unknown-accepted rate")
    z.set_defaults(func=cmd_analyze)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()