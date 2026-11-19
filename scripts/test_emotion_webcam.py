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
from smartattend.emotion.inference import TorchEmotionClassifier, apply_neutral_gate, ema_smooth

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


def draw_side_panel(
    frame: np.ndarray,
    probs: np.ndarray | None,
    pred_label: str,
    target: str | None,
    model: str,
    fps: float,
    use_ema: bool,
    use_neutral_gate: bool = True,
    alpha: float = 0.35,
    neutral_gate_thresh: float = 0.12,
) -> None:
    """Draw a dedicated dark lateral UI table showing probabilities and controls."""
    h, w = frame.shape[:2]
    panel_w = 260
    # Paint right panel dark grey/black
    frame[:, -panel_w:] = (28, 28, 28)

    # Header
    cv2.putText(frame, f"Model: {model}  FPS: {fps:.1f}", (w - panel_w + 15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    cv2.line(frame, (w - panel_w + 10, 58), (w - 10, 58), (70, 70, 70), 1)

    target_str = target.upper() if target else "FREE RUN"
    cv2.putText(frame, f"TARGET: {target_str}", (w - panel_w + 15, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.line(frame, (w - panel_w + 10, 95), (w - 10, 95), (70, 70, 70), 1)

    # Emotion table with percentage bars
    bar_x = w - panel_w + 85
    max_bar = 95
    for i, emo in enumerate(EMOTION_LABELS):
        y = 125 + i * 32
        p = float(probs[i]) if probs is not None else 0.0
        is_top = (emo == pred_label)
        text_col = (0, 255, 0) if is_top else (220, 220, 220)
        cv2.putText(frame, f"{emo[:7].capitalize():<7}", (w - panel_w + 15, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_col, 1)

        # Bar track & active fill
        cv2.rectangle(frame, (bar_x, y - 4), (bar_x + max_bar, y + 10), (50, 50, 50), -1)
        bw = int(max_bar * np.clip(p, 0.0, 1.0))
        bar_col = (0, 220, 0) if is_top else (180, 140, 50)
        if bw > 0:
            cv2.rectangle(frame, (bar_x, y - 4), (bar_x + bw, y + 10), bar_col, -1)
        cv2.putText(frame, f"{p * 100:4.1f}%", (bar_x + max_bar + 6, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)

    # Footer controls
    cv2.line(frame, (w - panel_w + 10, h - 85), (w - 10, h - 85), (70, 70, 70), 1)
    ema_str = f"ON ({alpha:.2f})" if use_ema else "OFF"
    gate_str = f"ON ({neutral_gate_thresh:.2f})" if use_neutral_gate else "OFF"
    cv2.putText(frame, f"EMA: {ema_str} [E] | GATE: {gate_str} [G]", (w - panel_w + 15, h - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (100, 255, 100) if (use_ema or use_neutral_gate) else (100, 100, 255), 1)
    cv2.putText(frame, "Cycle: [C] | Log: [S]", (w - panel_w + 15, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.putText(frame, "Quit: [Q]", (w - panel_w + 15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam Emotion Probe & Hard-Class Tester")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "mini_xception"])
    parser.add_argument("--member", type=str, default="Tester", help="Team member name")
    parser.add_argument("--out_csv", type=Path, default=REPO_ROOT / "results" / "tables" / "webcam_test_log.csv")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1-frame verification and exit")
    parser.add_argument("--alpha", type=float, default=0.35, help="EMA smoothing factor")
    parser.add_argument("--neutral-gate", type=float, default=0.12, help="Neutral gating threshold margin")
    parser.add_argument("--no-neutral-gate", action="store_true", help="Disable neutral gating")
    parser.add_argument("--no-ema", action="store_true", help="Disable EMA temporal smoothing")
    parser.add_argument("--duration", type=float, default=None, help="Automatic test duration in seconds")
    parser.add_argument("--auto-log", action="store_true", help="Automatically log every frame to CSV")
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
    use_ema = not args.no_ema
    use_neutral_gate = not args.no_neutral_gate
    smoothed: np.ndarray | None = None
    fps = 0.0
    start_time = time.time()
    prev_time = start_time

    print("\nControls: [C] Cycle target | [E] Toggle EMA | [G] Toggle Gate | [S] Log sample | [Q] Quit\n")

    while True:
        if args.duration is not None and (time.time() - start_time) >= args.duration:
            print(f"[INFO] Duration limit reached ({args.duration}s). Exiting.")
            break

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
            smoothed = ema_smooth(smoothed, res.probs, alpha=args.alpha) if use_ema else res.probs
            probs = smoothed
            pred_label = apply_neutral_gate(probs, threshold=args.neutral_gate if use_neutral_gate else 0.0)
            pred_idx = EMOTION_LABELS.index(pred_label)
            conf = float(probs[pred_idx])

            target = target_emotions[target_idx]
            box_col = (0, 255, 0) if (target and target.lower() == pred_label.lower()) else (0, 200, 255)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), box_col, 2)
            cv2.putText(frame, f"{pred_label.upper()} ({conf:.0%})", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_col, 2)

            if args.auto_log or args.duration is not None:
                log_sample(args.out_csv, args.member, target_emotions[target_idx], pred_label, conf, args.model)
        else:
            smoothed = None

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-6)
        prev_time = now

        # Draw the dark side UI table
        draw_side_panel(
            frame=frame,
            probs=probs,
            pred_label=pred_label,
            target=target_emotions[target_idx],
            model=args.model,
            fps=fps,
            use_ema=use_ema,
            use_neutral_gate=use_neutral_gate,
            alpha=args.alpha,
            neutral_gate_thresh=args.neutral_gate,
        )

        cv2.imshow("SmartAttend - Emotion Probe", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("c"):
            target_idx = (target_idx + 1) % len(target_emotions)
        elif key == ord("e"):
            use_ema = not use_ema
            smoothed = None
        elif key == ord("g"):
            use_neutral_gate = not use_neutral_gate
        elif key == ord("s") and detections:
            log_sample(args.out_csv, args.member, target_emotions[target_idx], pred_label, conf, args.model)
            print(f"[LOG] Sample saved: {pred_label} ({conf:.2f})")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
