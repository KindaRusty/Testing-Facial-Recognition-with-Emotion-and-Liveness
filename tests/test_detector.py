"""Contract tests for the MediaPipe face detector (issue #18). No webcam needed."""

import math

import cv2
import numpy as np
import pytest

from smartattend.common.interfaces import FACE_SIZE, FaceDetector
from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector, align_face


@pytest.fixture(scope="module")
def detector():
    det = MediaPipeFaceDetector(margin=0.6)
    yield det
    det.close()


def test_implements_the_face_detector_interface(detector):
    assert isinstance(detector, FaceDetector)


def test_blank_frame_has_no_faces(detector):
    assert detector.detect(np.zeros((480, 640, 3), dtype=np.uint8)) == []


def test_empty_input_is_handled(detector):
    assert detector.detect(None) == []
    assert detector.detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []


def test_aligned_crop_has_the_contract_shape_and_dtype():
    frame = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    out = align_face(frame, (320.0, 240.0), 200.0, 0.0)
    assert out.shape == (FACE_SIZE, FACE_SIZE, 3)
    assert out.dtype == np.uint8


def test_crop_is_rgb_not_bgr():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, :] = (255, 0, 0)  # pure blue in OpenCV's BGR order
    out = align_face(frame, (320.0, 240.0), 200.0, 0.0)
    assert tuple(out[FACE_SIZE // 2, FACE_SIZE // 2]) == (0, 0, 255)  # blue in RGB order


def test_alignment_levels_the_eyes():
    # Two white "eyes" 80 px apart, tilted by 20 degrees: after alignment they must be level.
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    cx, cy, tilt = 400.0, 300.0, 20.0
    dx, dy = 40 * math.cos(math.radians(tilt)), 40 * math.sin(math.radians(tilt))
    left, right = (cx - dx, cy - dy), (cx + dx, cy + dy)
    for x, y in (left, right):
        cv2.circle(frame, (int(round(x)), int(round(y))), 6, (255, 255, 255), -1)

    angle = math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))
    out = align_face(frame, (cx, cy), 200.0, angle)

    gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    n, _, _, centres = cv2.connectedComponentsWithStats((gray > 128).astype(np.uint8))
    eyes = centres[1:]  # drop the background component
    assert len(eyes) == 2
    assert abs(eyes[0][1] - eyes[1][1]) < 1.5  # same height, within about a pixel
    assert abs(eyes.mean(axis=0)[0] - FACE_SIZE / 2) < 1.5  # centred horizontally


def test_crop_near_the_frame_edge_is_padded_not_an_error():
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    out = align_face(frame, (10.0, 10.0), 300.0, 0.0)  # most of the crop lies outside the frame
    assert out.shape == (FACE_SIZE, FACE_SIZE, 3)
    assert int(out.min()) == 128  # border pixels are replicated, no black fill