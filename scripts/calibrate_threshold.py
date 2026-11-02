"""Choose the recognition threshold from real webcam scores (issue #22).

The threshold in config.yaml came from the Kaggle verification pairs; on the demo webcam
everyone shares the camera, background and light, so scores between different people are
higher. This script measures them.

Usage (close the app first; register at least 2 people in the app before):
    python scripts/calibrate_threshold.py --person EMP001 --seconds 10   # EMP001 sits in front of the camera
    python scripts/calibrate_threshold.py --person EMP002 --seconds 10   # then the next person, ...
    python scripts/calibrate_threshold.py --report                      # suggested threshold
    python scripts/calibrate_threshold.py --reset                       # start a new session

Each frame of the person is compared with every registered template and written to
results/tables/webcam_scores.csv. Turn your head slightly and change distance while recording.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from smartattend.app.calibration import append_rows, read_rows, summarise
from smartattend.common.config import DEFAULT_CONFIG, load_config, resolve

DEFAULT_OUT = "results/tables/webcam_scores.csv"


def record(cfg: dict, person: str, seconds: float, camera: int, out: Path, preview: bool) -> None:
    import cv2

    from smartattend.app.face_gallery import FaceGallery
    from smartattend.app.models_loader import load_models
    from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector

    models = load_models(cfg)
    for warning in models.warnings:
        print(f"WARNING {warning}")
    rec = cfg["recognition"]
    gallery = FaceGallery(resolve(cfg["paths"]["database"]), rec["metric"], rec["threshold"],
                          model_tag=models.recognition_tag)
    if person not in gallery:
        raise SystemExit(f"{person} is not registered for the current model ({models.recognition_tag}). "
                         "Register them in the app first.")
    if len(gallery) < 2:
        raise SystemExit("Register at least 2 people: other-person scores are what the threshold must reject.")

    detector = MediaPipeFaceDetector.from_config(cfg)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {camera}. Close the app and other apps using the camera.")
    print(f"Recording {person} for {seconds:.0f} s: look at the camera, turn your head slightly, move closer/further.")
    rows, frames = [], 0
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # same mirrored view as the app
            faces = detector.detect(frame)
            if faces:
                face = faces[0]  # most confident face = the person being recorded
                stamp = datetime.now().isoformat(timespec="seconds")
                for candidate, score in gallery.scores(models.embedder.embed(face.face)).items():
                    rows.append({"timestamp": stamp, "person": person, "candidate": candidate,
                                 "score": f"{score:.5f}", "metric": rec["metric"],
                                 "model_tag": models.recognition_tag})
                frames += 1
                x, y, w, h = face.box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            if preview:
                cv2.putText(frame, f"{person}: {frames} frames (Q to stop)", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                try:
                    cv2.imshow("SmartAttend - threshold calibration", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:  # OpenCV built without a GUI
                    preview = False
    finally:
        cap.release()
        if preview:
            cv2.destroyAllWindows()
        detector.close()
        gallery.close()
    append_rows(out, rows)
    print(f"Saved {frames} frames x {len(gallery)} templates to {out}")


def report(out: Path) -> None:
    if not out.is_file():
        raise SystemExit(f"{out} does not exist: record some people with --person first.")
    rows = read_rows(out)
    s = summarise(rows)
    tag = rows[-1]["model_tag"]
    print(f"Model {tag}, metric {s.metric}: {s.genuine.size} same-person and {s.impostor.size} other-person scores")
    for label, scores in (("same person ", s.genuine), ("other person", s.impostor)):
        print(f"  {label}: min {scores.min():.3f}  median {np.median(scores):.3f}  max {scores.max():.3f}")
    if s.separable:
        print("Scores are SEPARABLE on this webcam.")
    else:
        print("Scores OVERLAP: some other-person frames score as high as same-person frames.\n"
              "The threshold below keeps other-person accepts <= 1%. If it also rejects many same-person frames,\n"
              "the model must improve (Triplet/ArcFace, #14/#15) or people must register in the demo conditions.")
    unit = "cosine similarity" if s.metric == "cosine" else "euclidean distance"
    print(f"Suggested recognition.threshold: {s.config_threshold:.3f} ({unit})")
    print(f"  accepts {s.genuine_accept_rate:.0%} of same-person frames and {s.impostor_accept_rate:.1%} "
          "of other-person frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--person", help="employee ID of the person in front of the camera")
    action.add_argument("--report", action="store_true", help="summarise the recorded scores")
    action.add_argument("--reset", action="store_true", help="delete the recorded scores")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--camera", type=int, help="camera index (default: app.camera_index)")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out", default=DEFAULT_OUT, help="score CSV, relative to the repository root")
    parser.add_argument("--no-preview", action="store_true", help="do not open a preview window")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = resolve(args.out)
    if args.reset:
        out.unlink(missing_ok=True)
        print(f"Deleted {out}")
    elif args.report:
        report(out)
    else:
        camera = cfg["app"]["camera_index"] if args.camera is None else args.camera
        record(cfg, args.person, args.seconds, camera, out, preview=not args.no_preview)


if __name__ == "__main__":
    main()
