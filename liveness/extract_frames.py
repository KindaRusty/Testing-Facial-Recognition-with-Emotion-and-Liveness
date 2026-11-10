"""
Extract face crops from raw videos for liveness training.

Expected input layout (one folder per person, so we can split by person later):
    data/raw/{real,spoof}/<person_id>/<video>.mp4

Output (person + video encoded in the filename):
    data/processed/spoof/{real,spoof}/<person_id>__<video>__f000005.jpg   (112x112)

Usage:
    python liveness/extract_frames.py
    python liveness/extract_frames.py --raw data/raw --out data/processed/spoof --every 5
"""
import argparse
from pathlib import Path

import cv2

# TODO: fix this import to match Hung's module once his detector issue lands.
from detector import MediaPipeFaceDetector  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
SIZE = 112


def crop_face(detector, frame_bgr):
    """Return a 112x112 BGR face crop, or None if no face is found.

    This is the ONE place to adapt to Hung's API. It must use the same crop
    logic as the live app so training and inference see identical inputs.
    Assumed API: detector.detect(frame) -> list of (x, y, w, h) boxes.
    If his detector already returns a cropped face, return that instead.
    """
    boxes = detector.detect(frame_bgr)
    if not boxes:
        return None
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])  # largest face
    x, y = max(x, 0), max(y, 0)
    face = frame_bgr[y:y + h, x:x + w]
    if face.size == 0:
        return None
    return cv2.resize(face, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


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
    detector = MediaPipeFaceDetector()
    counts = {"real": 0, "spoof": 0}

    for label in ("real", "spoof"):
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

    print("\nImage counts (report these at the Sunday meeting):")
    for label, n in counts.items():
        print(f"  {label}: {n}")


if __name__ == "__main__":
    main()