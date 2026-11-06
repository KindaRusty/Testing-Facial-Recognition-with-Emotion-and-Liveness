"""Webcam test and hard-class diagnostic harness for Emotion Recognition.

Usage:
    python scripts/test_emotion_webcam.py
    python scripts/test_emotion_webcam.py --camera 0 --model resnet18 --member Hung
    python scripts/test_emotion_webcam.py --smoke-test
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from smartattend.common.config import load_config
from smartattend.common.interfaces import EMOTION_LABELS
from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector
from smartattend.emotion.inference import TorchEmotionClassifier, ema_smooth

REPO_ROOT = Path(__file__).resolve().parents[1]


def log_sample(out_csv: Path, member: str, target: str | None, pred: str, conf: float, model: str) -> None:
    """Append a webcam trial observation to CSV."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = out_csv.is_file()
    match = (target.lower() == pred.lower()) if target else None
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["timestamp", "member", "target_emotion", "predicted_emotion", "confidence", "match", "model"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), member, target or "unspecified", pred, f"{conf:.4f}", match, model])


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam Emotion Probe & Hard-Class Tester")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "mini_xception"])
    parser.add_argument("--member", type=str, default="Tester", help="Team member name")
    parser.add_argument("--out_csv", type=Path, default=REPO_ROOT / "results" / "tables" / "webcam_test_log.csv")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1-frame verification and exit")
    args = parser.parse_args()

    cfg = load_config()
    weights = REPO_ROOT / "weights" / "emotion" / f"{args.model}_best.pth"
    classifier = TorchEmotionClassifier(weights=weights, cfg_emo=cfg.get("emotion"), device="cpu")

    if args.smoke_test:
        dummy = np.full((112, 112, 3), 128, dtype=np.uint8)
        res = classifier.predict(dummy)
        log_sample(args.out_csv, args.member, "happy", res.label, float(res.probs.max()), args.model)
        print(f"[OK] Smoke test passed: {res.label} ({res.probs.max():.2f})")
        return

    detector = MediaPipeFaceDetector.from_config(cfg)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.camera}. Use --smoke-test if headless.")

    target_emotions = [None, *EMOTION_LABELS]
    target_idx = 0
    use_ema = True
    smoothed: np.ndarray | None = None
    fps = 0.0
    prev_time = time.time()

    print("\nControls: [C] Cycle target | [E] Toggle EMA | [S] Log sample | [Q] Quit\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        detections = detector.detect(frame)

        probs: np.ndarray | None = None
        pred_label = "NO FACE"
        conf = 0.0

        if detections:
            det = detections[0]
            x, y, bw, bh = det.box
            res = classifier.predict(det.face)
            smoothed = ema_smooth(smoothed, res.probs, alpha=0.3) if use_ema else res.probs
            probs = smoothed
            pred_idx = int(np.argmax(probs))
            pred_label = EMOTION_LABELS[pred_idx]
            conf = float(probs[pred_idx])

            target = target_emotions[target_idx]
            box_col = (0, 255, 0) if (target and target.lower() == pred_label.lower()) else (0, 200, 255)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), box_col, 2)
            cv2.putText(frame, f"{pred_label.upper()} ({conf:.0%})", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_col, 2)
        else:
            smoothed = None

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-6)
        prev_time = now

        # On-screen text overlay
        target_name = target_emotions[target_idx] or "None"
        cv2.putText(frame, f"Model: {args.model} | FPS: {fps:.1f} | EMA: {'ON' if use_ema else 'OFF'} | Target: {target_name.upper()}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if probs is not None:
            for i, emo in enumerate(EMOTION_LABELS):
                col = (0, 255, 0) if emo == pred_label else (200, 200, 200)
                cv2.putText(frame, f"{emo:<8}: {probs[i]:.0%}", (10, 55 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

        cv2.imshow("SmartAttend - Emotion Probe", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("c"):
            target_idx = (target_idx + 1) % len(target_emotions)
        elif key == ord("e"):
            use_ema = not use_ema
            smoothed = None
        elif key == ord("s") and detections:
            log_sample(args.out_csv, args.member, target_emotions[target_idx], pred_label, conf, args.model)
            print(f"[LOG] Sample saved: {pred_label} ({conf:.2f})")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
