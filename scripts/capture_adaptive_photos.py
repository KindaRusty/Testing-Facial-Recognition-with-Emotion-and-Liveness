"""Capture the photos for the adaptive-template evaluation (issue #16 B, Member 1).

Saves full webcam frames (JPG) into the folders scripts/adaptive_photo_eval.py reads:
    data/adaptive_eval/<person>/enroll/          5 normal photos
    data/adaptive_eval/<person>/updates/         20 photos with the CHANGED look (hat, glasses or dim light)
    data/adaptive_eval/<person>/probes/          10 more photos with the SAME changed look
    data/adaptive_eval/<person>/probes_normal/   5 more normal photos (optional check)

Examples (repo root, one set per run; keep the same changed look for updates and probes):
    python scripts/capture_adaptive_photos.py --person hung --set enroll
    python scripts/capture_adaptive_photos.py --person hung --set updates --auto 1.5
    python scripts/capture_adaptive_photos.py --person hung --set probes --auto 1.5
    python scripts/capture_adaptive_photos.py --person hung --set probes_normal

Keys: SPACE = take a photo (only if a face is visible), BACKSPACE = delete the last one, Q = stop.
With --auto SECONDS a photo is taken by itself every SECONDS while a face is visible.

Privacy: these are real face photos. Keep data/adaptive_eval out of git and share nothing.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

WINDOW = "SmartAttend photo capture"
DEFAULT_COUNT = {"enroll": 5, "updates": 20, "probes": 10, "probes_normal": 5}
HINT = {
    "enroll": "NORMAL look, small head turns",
    "updates": "CHANGED look (hat / glasses / dim light), vary a little",
    "probes": "SAME changed look as updates, new shots",
    "probes_normal": "NORMAL look again",
}


def main() -> None:
    import cv2

    from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", required=True, help="folder name, e.g. hung")
    ap.add_argument("--set", required=True, choices=list(DEFAULT_COUNT))
    ap.add_argument("--n", type=int, default=0, help="photos to take (default depends on the set)")
    ap.add_argument("--root", default="data/adaptive_eval")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--auto", type=float, default=0.0, help="take a photo every N seconds while a face is visible")
    args = ap.parse_args()

    target = args.n or DEFAULT_COUNT[args.set]
    folder = Path(args.root) / args.person / args.set
    folder.mkdir(parents=True, exist_ok=True)
    next_no = len(list(folder.glob("*.jpg"))) + 1  # never overwrite earlier photos

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}. Try --camera 1.")
    detector = MediaPipeFaceDetector.from_config()

    saved: list[Path] = []
    note = ""
    last_shot = time.monotonic()
    try:
        while len(saved) < target:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("The camera returned no frame.")
            faces = detector.detect(frame)
            face = max(faces, key=lambda f: f.box[2] * f.box[3]) if faces else None

            def take() -> None:
                nonlocal next_no, note, last_shot
                path = folder / f"{next_no:03d}.jpg"
                cv2.imwrite(str(path), frame)
                saved.append(path)
                next_no += 1
                last_shot = time.monotonic()
                note = f"saved {path.name}"

            if args.auto and face is not None and time.monotonic() - last_shot >= args.auto:
                take()

            view = frame.copy()
            if face is not None:
                x, y, w, h = face.box
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 200, 0), 2)
            lines = [f"{args.person} / {args.set}: {len(saved)}/{target}  ({HINT[args.set]})",
                     "SPACE photo | BACKSPACE undo | Q stop" + (f" | auto every {args.auto:g}s" if args.auto else ""),
                     note if face is not None else "NO FACE detected - move closer / add light"]
            for row, text in enumerate(lines):
                cv2.putText(view, text, (10, 25 + 28 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 8 and saved:  # BACKSPACE: delete the last photo
                saved.pop().unlink(missing_ok=True)
                note = "deleted the last photo"
            elif key == 32:  # SPACE
                if face is None:
                    note = "NO FACE detected - not saved"
                else:
                    take()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
    print(f"Saved {len(saved)} photo(s) in {folder}")


if __name__ == "__main__":
    main()