"""Compare webcam crops with training images (TV1 Step 9).

Run:  python scripts/compare_crops.py            (add --camera 1 if needed)
Keys: SPACE = save the current aligned crop,  Q = finish (also stops after 10 crops)

Saves results/figures/crop_comparison.png with three rows:
  1. your aligned webcam crops (112x112, what the detector returns)
  2. the same crops as the model will see them (shrunk to 64x64, shown enlarged)
  3. random training images from the face dataset (64x64, shown enlarged)
Judge rows 2 and 3 against each other: face size, eye height and border width
should look similar. If not, adjust face.margin in configs/config.yaml.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from smartattend.common.config import load_config, resolve
from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector

N = 10
CFG = load_config()
TRAIN_DIR = Path(resolve(CFG["paths"]["data_root"])) / "raw" / "face_kaggle" / "classification_data" / "train_data"


def model_view(face_rgb: np.ndarray, small: int = 64) -> np.ndarray:
    tiny = cv2.resize(face_rgb, (small, small), interpolation=cv2.INTER_AREA)
    return cv2.resize(tiny, (face_rgb.shape[1], face_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)


def dataset_images(n: int, size: int) -> list[np.ndarray]:
    rng = random.Random(0)
    ids = rng.sample(sorted(p for p in TRAIN_DIR.iterdir() if p.is_dir()), n)
    out = []
    for d in ids:
        img = cv2.imread(str(sorted(d.iterdir())[0]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        out.append(cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--dshow", action="store_true", help="Windows: use the DirectShow camera backend")
    args = ap.parse_args()

    det = MediaPipeFaceDetector.from_config(CFG)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if args.dshow else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera} (close Zoom/Teams, or try --camera 1)")

    crops: list[np.ndarray] = []
    failed = 0
    while len(crops) < N:
        ok, frame = cap.read()
        if not ok:
            failed += 1
            if failed > 60:
                print("Stopped: the camera opened but gave no frames. Try --dshow or --camera 1, "
                      "and close Zoom/Teams/the Camera app.")
                break
            cv2.waitKey(30)
            continue
        failed = 0
        faces = det.detect(frame)
        shown = frame.copy()
        for f in faces:
            x, y, w, h = f.box
            cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(shown, f"saved {len(crops)}/{N}  SPACE=save  Q=finish", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("camera", shown)
        if faces:
            cv2.imshow("aligned crop", cv2.cvtColor(faces[0].face, cv2.COLOR_RGB2BGR))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            print("Stopped: Q pressed in the camera window.")
            break
        if key == 32 and faces:
            crops.append(faces[0].face.copy())
    cap.release()
    cv2.destroyAllWindows()
    det.close()

    if not crops:
        raise SystemExit("No crops saved - nothing to compare.")

    size = crops[0].shape[0]
    rows = [
        np.hstack(crops),
        np.hstack([model_view(c) for c in crops]),
        np.hstack(dataset_images(len(crops), size)),
    ]
    sheet = cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)
    out = Path(resolve(CFG["paths"]["results_root"])) / "figures" / "crop_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()