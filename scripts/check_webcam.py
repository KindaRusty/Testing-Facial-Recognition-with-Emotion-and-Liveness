"""Kiểm tra webcam + MediaPipe face detection. Chạy:  python scripts/check_webcam.py

Hiện khung mặt và FPS. Nhấn Q để thoát. Thêm --camera 1 nếu máy có nhiều camera.
"""

from __future__ import annotations

import argparse
import time

import cv2
import mediapipe as mp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(
            f"Không mở được camera {args.camera}. Thử --camera 1, đóng Zoom/Teams, "
            "hoặc cấp quyền camera cho Terminal/VS Code (macOS: System Settings > Privacy > Camera)."
        )

    detector = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.6)
    prev = time.time()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        h, w = frame.shape[:2]
        for det in result.detections or []:
            box = det.location_data.relative_bounding_box
            x, y = int(box.xmin * w), int(box.ymin * h)
            cv2.rectangle(frame, (x, y), (x + int(box.width * w), y + int(box.height * h)), (0, 255, 0), 2)
            cv2.putText(frame, f"{det.score[0]:.2f}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("SmartAttend - webcam check (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
