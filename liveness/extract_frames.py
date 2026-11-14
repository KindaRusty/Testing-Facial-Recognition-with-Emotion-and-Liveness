"""
Extract face crops from raw videos for liveness training.

Expected input layout (one folder per person, so we can split by person later):
    data/raw/{real,spoof}/<person_id>/<video>.mp4

Output (person + video encoded in the filename):
    data/processed/spoof/{real,spoof}/<person_id>__<video>__f000005.jpg   (112x112)

Usage:
    python liveness/extract_frames.py
    python liveness/extract_frames.py --raw data/raw --out data/processed/spoof --every 5
    python liveness/extract_frames.py --raw data/raw/spoof_selfcollected --out data/processed/spoof_self
"""
import argparse
import sys
from pathlib import Path

import cv2

# Let `python liveness/extract_frames.py` find src/smartattend even without `pip install -e .`
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def crop_face(detector, frame_bgr):
    """Return the aligned 112x112 BGR face crop of the largest face, or None.

    Uses the app's own detector (smartattend MediaPipeFaceDetector), whose
    detect() returns DetectedFace objects with an already aligned RGB crop
    (same margin as the live app), so training and inference see identical inputs.
    """
    faces = detector.detect(frame_bgr)
    if not faces:
        return None
    best = max(faces, key=lambda f: f.box[2] * f.box[3])  # largest face
    if best.face is None or best.face.size == 0:
        return None
    return cv2.cvtColor(best.face, cv2.COLOR_RGB2BGR)  # imwrite expects BGR


def process_video(detector, video_path, out_dir, person, every):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ! cannot open {video_path}")
        return 0, 0
    saved = skipped = idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every == 0:
            face = crop_face(detector, frame)
            if face is None:
                skipped += 1
            else:
                name = f"{person}__{video_path.stem}__f{idx:06d}.jpg"
                cv2.imwrite(str(out_dir / name), face)
                saved += 1
        idx += 1
    cap.release()
    return saved, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/spoof")
    ap.add_argument("--every", type=int, default=5, help="keep every Nth frame")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    if not any((raw / label).is_dir() for label in ("real", "spoof")):
        raise SystemExit(f"Expected {raw}/real/<person_id>/*.mp4 and/or {raw}/spoof/<person_id>/*.mp4")

    # imported here so crop_face/process_video can be tested without mediapipe
    from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector

    detector = MediaPipeFaceDetector.from_config()  # same size/margin as the app
    counts = {"real": 0, "spoof": 0}

    for label in ("real", "spoof"):
        if not (raw / label).is_dir():
            print(f"[{label}] no folder {raw / label}, skipping")
            continue
        out_dir = out / label
        out_dir.mkdir(parents=True, exist_ok=True)
        for person_dir in sorted(p for p in (raw / label).glob("*") if p.is_dir()):
            for video in sorted(person_dir.iterdir()):
                if video.suffix.lower() not in VIDEO_EXTS:
                    continue
                saved, skipped = process_video(
                    detector, video, out_dir, person_dir.name, args.every
                )
                counts[label] += saved
                print(f"[{label}] {person_dir.name}/{video.name}: "
                      f"{saved} saved, {skipped} no-face")
    detector.close()

    print("\nImage counts (report these at the Sunday meeting):")
    for label, n in counts.items():
        print(f"  {label}: {n}")


if __name__ == "__main__":
    main()