"""MediaPipe face detector + alignment (Member 1).

Implements FaceDetector from common/interfaces.py:
    detect(frame_bgr) -> list[DetectedFace]  (box, aligned RGB crop, score)

Alignment (one affine warp, so it is fast enough for webcam FPS):
  1. take MediaPipe's box and its two eye keypoints;
  2. rotate so the eye line is horizontal;
  3. crop a square of side  max(w, h) * (1 + 2 * margin)  centred on the box;
  4. resize to size x size (112) and convert BGR -> RGB.
Pixels outside the frame are filled by replicating the border.

`margin` MUST match the cropping of the training data. Measured on the face
dataset: MediaPipe's box fills ~0.46 of the image side -> margin ~0.60.
"""

from __future__ import annotations

import math

import cv2
import mediapipe as mp
import numpy as np

from smartattend.common.config import load_config
from smartattend.common.interfaces import FACE_SIZE, DetectedFace, FaceDetector


def align_face(
    frame_bgr: np.ndarray,
    center: tuple[float, float],
    side: float,
    angle_deg: float,
    size: int = FACE_SIZE,
) -> np.ndarray:
    """Rotate by angle_deg around `center`, crop a `side`-pixel square, resize to `size`.

    angle_deg = degrees(atan2(dy, dx)) of the vector from the left eye to the right
    eye (image coordinates); that rotation makes the eye line horizontal.
    Returns an RGB uint8 array of shape (size, size, 3).
    """
    m = cv2.getRotationMatrix2D(center, angle_deg, size / side)
    m[0, 2] += size / 2 - center[0]
    m[1, 2] += size / 2 - center[1]
    out = cv2.warpAffine(
        frame_bgr, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


class MediaPipeFaceDetector(FaceDetector):
    def __init__(
        self,
        size: int = FACE_SIZE,
        margin: float = 0.60,
        min_confidence: float = 0.6,
        min_side_px: int = 60,
        model_selection: int = 0,
    ):
        self.size = size
        self.margin = margin
        self.min_confidence = min_confidence
        self.min_side_px = min_side_px
        # model_selection 0 = short range (faces within ~2 m), right for a webcam
        self._det = mp.solutions.face_detection.FaceDetection(
            model_selection=model_selection, min_detection_confidence=min_confidence
        )

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> "MediaPipeFaceDetector":
        face = (cfg or load_config())["face"]
        return cls(size=face["size"], margin=face["margin"], min_confidence=face["min_confidence"])

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        result = self._det.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not result.detections:
            return []

        faces: list[DetectedFace] = []
        for det in result.detections:
            score = float(det.score[0])
            if score < self.min_confidence:
                continue
            bb = det.location_data.relative_bounding_box
            bw, bh = bb.width * w, bb.height * h
            if min(bw, bh) < self.min_side_px:
                continue

            cx, cy = (bb.xmin + bb.width / 2) * w, (bb.ymin + bb.height / 2) * h
            kp = det.location_data.relative_keypoints  # [0]/[1] are the two eyes
            (ax, ay), (bx, by) = (kp[0].x * w, kp[0].y * h), (kp[1].x * w, kp[1].y * h)
            if ax > bx:  # order by x so a mirrored frame cannot flip the face upside down
                ax, ay, bx, by = bx, by, ax, ay
            angle = math.degrees(math.atan2(by - ay, bx - ax))

            side = max(bw, bh) * (1 + 2 * self.margin)
            face = align_face(frame_bgr, (cx, cy), side, angle, self.size)

            x0, y0 = max(int(round(bb.xmin * w)), 0), max(int(round(bb.ymin * h)), 0)
            x1, y1 = min(int(round((bb.xmin + bb.width) * w)), w), min(int(round((bb.ymin + bb.height) * h)), h)
            faces.append(DetectedFace(box=(x0, y0, x1 - x0, y1 - y0), face=face, score=score))

        faces.sort(key=lambda f: f.score, reverse=True)
        return faces

    def close(self) -> None:
        self._det.close()