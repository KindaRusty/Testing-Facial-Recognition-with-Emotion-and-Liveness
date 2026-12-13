"""The four networks, with the same preprocessing as SmartAttend.

ncnn runs the three face networks: on the UNO Q it is more than twice as fast as ONNX Runtime.
"""
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import ncnn
import numpy as np
import onnxruntime as ort
from PIL import Image

FOLDER = Path(__file__).parent / "models"
META = json.loads((FOLDER / "meta.json").read_text())
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


THREADS = 2  # Leave CPU time for the camera and HTTP video stream on the four-core UNO Q.


class Network:
    """A network loaded from models/<name>; subclasses implement run()."""

    def __init__(self, name, shape):
        self.name, self.shape = name, shape

    def benchmark(self, runs=10):
        """Mean milliseconds per run."""
        x = np.random.default_rng(0).random(self.shape, dtype=np.float32)
        for _ in range(3):
            self.run(x)
        start = time.perf_counter()
        for _ in range(runs):
            self.run(x)
        return (time.perf_counter() - start) / runs * 1000


class OnnxNetwork(Network):
    def __init__(self, name, shape):
        super().__init__(name, shape)
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        # Idle threads must sleep: by default they spin and take the CPU away from the other networks
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(FOLDER / f"{name}.onnx"), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def run(self, x):
        return self.session.run(None, {self.input: x[None]})


class NcnnNetwork(Network):
    def __init__(self, name, shape):
        super().__init__(name, shape)
        self.net = ncnn.Net()
        self.net.opt.num_threads = THREADS
        self.net.opt.openmp_blocktime = 0  # Same reason as allow_spinning above
        for load, kind in ((self.net.load_param, "param"), (self.net.load_model, "bin")):
            if load(str(FOLDER / f"{name}.ncnn.{kind}")) != 0:
                raise RuntimeError(f"Cannot load {name}.ncnn.{kind}")

    def run(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        with self.net.create_extractor() as extractor:
            data = ncnn.Mat(x)  # Shares memory with x, which stays alive until we return
            extractor.input("in0", data)
            status, out = extractor.extract("out0")
            if status != 0:
                raise RuntimeError(f"{self.name} failed with status {status}")
            return np.array(out).copy()


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


@dataclass
class Face:
    box: tuple  # x, y, w, h in pixels
    crop: np.ndarray  # Aligned RGB face
    score: float


def _anchors():
    centers = []
    for cells, per_cell in ((16, 2), (8, 6)):
        c = (np.arange(cells) + 0.5) / cells
        y, x = np.meshgrid(c, c, indexing="ij")
        centers.append(np.repeat(np.stack([x.ravel(), y.ravel()], 1), per_cell, axis=0))
    return np.concatenate(centers).astype(np.float32)


class Detector:
    """MediaPipe's short-range face detector, without the mediapipe package."""

    SIZE = 128

    def __init__(self):
        self.net = OnnxNetwork("detector", (self.SIZE, self.SIZE, 3))
        self.anchors = _anchors()
        cfg = META["face"]
        self.size, self.margin, self.min_score = cfg["size"], cfg["margin"], cfg["min_confidence"]
        self.min_side = 60

    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = self.SIZE / max(h, w)
        dx, dy = (self.SIZE - w * scale) / 2, (self.SIZE - h * scale) / 2
        to_input = np.array([[scale, 0, dx], [0, scale, dy]])
        small = cv2.warpAffine(frame, to_input, (self.SIZE, self.SIZE), flags=cv2.INTER_LINEAR)
        x = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1
        boxes, scores = self.net.run(x)
        scores = 1 / (1 + np.exp(-np.clip(scores[0, :, 0], -50, 50)))
        keep = np.flatnonzero(scores >= self.min_score)
        if not len(keep):
            return []

        # x, y, w, h and 6 keypoints, relative to the 128x128 input
        raw = boxes[0, keep] / self.SIZE
        raw[:, 0:2] += self.anchors[keep]
        raw[:, 4:] += np.tile(self.anchors[keep], 6)
        points = raw.reshape(-1, 8, 2) * self.SIZE
        points[:, [0, 2, 3, 4, 5, 6, 7]] -= (dx, dy)
        points /= scale

        faces = []
        for det, score in self._merge(points, scores[keep]):
            (cx, cy), (bw, bh), eye_a, eye_b = det[:4]
            if min(bw, bh) < self.min_side:
                continue
            if eye_a[0] > eye_b[0]:
                eye_a, eye_b = eye_b, eye_a
            angle = math.degrees(math.atan2(eye_b[1] - eye_a[1], eye_b[0] - eye_a[0]))
            side = max(bw, bh) * (1 + 2 * self.margin)
            x0, y0 = max(round(float(cx - bw / 2)), 0), max(round(float(cy - bh / 2)), 0)
            x1, y1 = min(round(float(cx + bw / 2)), w), min(round(float(cy + bh / 2)), h)
            crop = self._align(frame, (float(cx), float(cy)), float(side), angle)
            faces.append(Face((x0, y0, x1 - x0, y1 - y0), crop, float(score)))
        return faces

    @staticmethod
    def _merge(points, scores):
        """Average overlapping detections, weighted by score, as MediaPipe does."""
        order = list(np.argsort(-scores))
        corners = np.concatenate([points[:, 0] - points[:, 1] / 2, points[:, 0] + points[:, 1] / 2], 1)
        area = np.prod(points[:, 1], axis=1)
        while order:
            i, rest = order[0], np.array(order)
            size = np.minimum(corners[i, 2:], corners[rest, 2:]) - np.maximum(corners[i, :2], corners[rest, :2])
            overlap = np.prod(np.maximum(size, 0), axis=1)
            same = overlap / (area[i] + area[rest] - overlap) > 0.3
            same[0] = True
            group = rest[same]
            weight = scores[group] / scores[group].sum()
            yield np.tensordot(weight, points[group], 1), scores[i]
            order = list(rest[~same])

    def _align(self, frame, center, side, angle):
        m = cv2.getRotationMatrix2D(center, angle, self.size / side)
        m[0, 2] += self.size / 2 - center[0]
        m[1, 2] += self.size / 2 - center[1]
        out = cv2.warpAffine(frame, m, (self.size, self.size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _resize(face, size, mode="RGB"):
    image = Image.fromarray(face).convert(mode).resize((size, size), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255


class Liveness:
    def __init__(self):
        self.cfg = META["liveness"]
        self.net = NcnnNetwork("liveness", (3, self.cfg["size"], self.cfg["size"]))
        self.mean = np.array(self.cfg["mean"], dtype=np.float32)
        self.std = np.array(self.cfg["std"], dtype=np.float32)
        size = self.cfg["size"]
        levels = np.arange(256, dtype=np.float32)[:, None, None] / 255
        self.lookup = (levels - self.mean) / self.std
        self.normalized = np.empty((size, size, 3), dtype=np.float32)
        self.input = np.empty((3, size, size), dtype=np.float32)
        self.planes = tuple(self.input)

    def score(self, face):
        """Probability that the face is real and not a photo or a screen."""
        if face.shape == self.normalized.shape and face.dtype == np.uint8:
            # Detector crops are already aligned RGB at the model's input size.
            # Pipeline.process serializes access to these reusable buffers.
            cv2.LUT(face, self.lookup, dst=self.normalized)
            cv2.split(self.normalized, self.planes)
            x = self.input
        else:
            rgb = (_resize(face, self.cfg["size"]) - self.mean) / self.std
            x = rgb.transpose(2, 0, 1)
        return float(softmax(self.net.run(x))[self.cfg["live_index"]])


class Embedder:
    def __init__(self):
        self.size = META["recognition"]["size"]
        self.net = NcnnNetwork("recognition", (3, self.size, self.size))

    def embed(self, face):
        x = (_resize(face, self.size) - IMAGENET_MEAN) / IMAGENET_STD
        e = self.net.run(x.transpose(2, 0, 1))
        return e / np.linalg.norm(e)


class Emotion:
    def __init__(self, name):
        self.cfg = META[f"emotion_{name}"]
        self.net = NcnnNetwork(f"emotion_{name}", (1, self.cfg["size"], self.cfg["size"]))
        self.labels = self.cfg["labels"]

    def predict(self, face):
        """Probability of each label."""
        side = round(len(face) * self.cfg["crop"])
        start = (len(face) - side) // 2
        face = np.ascontiguousarray(face[start : start + side, start : start + side])
        x = (_resize(face, self.cfg["size"], "L") - 0.5) / 0.5
        return softmax(self.net.run(x[None]))

    def label(self, probs):
        """Best label; a weak sad or angry counts as neutral."""
        top = self.labels[int(np.argmax(probs))]
        if top in ("sad", "angry") and probs.max() - probs[self.labels.index("neutral")] < self.cfg["neutral_gate"]:
            return "neutral"
        return top
