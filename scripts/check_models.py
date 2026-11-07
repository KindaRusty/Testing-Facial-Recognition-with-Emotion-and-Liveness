"""Check which real models load and how fast they run (issues #51, #42 "Weights handed to Kien", #52).

Usage:
    python scripts/check_models.py                      # random face crop, 30 timed runs per model
    python scripts/check_models.py --image me.jpg       # a photo: also times the detector on it
    python scripts/check_models.py --strict             # exit code 1 if any module is still a DUMMY

Loads the models exactly like the app does (app/models_loader.py) but always with
use_dummy_models: false, so it shows what `use_dummy_models: false` would give right now.
Copy the weights from Drive into weights/ first (see weights/README.md and configs/config.yaml).
The ms/face column fills the latency table in docs/members/TV4_LEADER_INTEGRATION.md section 4.7.
"""

from __future__ import annotations

import argparse
import copy
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from smartattend.app.models_loader import load_models
from smartattend.common.config import load_config
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness
from smartattend.common.interfaces import FACE_SIZE

DUMMIES = (DummyEmbedder, DummyLiveness, DummyEmotion)


def time_ms(fn: Callable[[], object], runs: int) -> float:
    """Median wall time of `fn` in milliseconds, after one warm-up call."""
    fn()
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def face_from_image(path: Path, cfg: dict, runs: int) -> tuple[np.ndarray, float]:
    """Largest-confidence face crop of a photo, and the detector's ms per frame on it."""
    import cv2

    from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector

    frame = cv2.imread(str(path))
    if frame is None:
        sys.exit(f"Cannot read image {path}")
    detector = MediaPipeFaceDetector.from_config(cfg)
    try:
        faces = detector.detect(frame)
        if not faces:
            sys.exit(f"No face found in {path}")
        return faces[0].face, time_ms(lambda: detector.detect(frame), runs)
    finally:
        detector.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, help="photo with a face (default: a random 112x112 crop)")
    parser.add_argument("--runs", type=int, default=30, help="timed runs per model (default 30)")
    parser.add_argument("--strict", action="store_true", help="exit with code 1 if any module is a DUMMY")
    args = parser.parse_args()

    cfg = copy.deepcopy(load_config())
    cfg["app"]["use_dummy_models"] = False
    models = load_models(cfg)

    detection_ms = None
    if args.image:
        face, detection_ms = face_from_image(args.image, cfg, args.runs)
    else:
        face = np.random.default_rng(0).integers(0, 256, (FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)

    rows = [
        ("Liveness", models.liveness, cfg["liveness"]["weights"], lambda: models.liveness.check(face)),
        ("Recognition", models.embedder, cfg["recognition"]["weights"], lambda: models.embedder.embed(face)),
        ("Emotion", models.emotion, cfg["emotion"]["weights"], lambda: models.emotion.predict(face)),
    ]
    print(f"{'Module':<12} {'Model':<6} {'Class':<24} {'ms/face':>8}  Weights")
    if detection_ms is not None:
        print(f"{'Detection':<12} {'REAL':<6} {'MediaPipeFaceDetector':<24} {detection_ms:>8.1f}  (per frame)")
    total, dummies = detection_ms or 0.0, []
    for module, model, weights, run in rows:
        is_dummy = isinstance(model, DUMMIES)
        ms = time_ms(run, args.runs)
        total += ms
        if is_dummy:
            dummies.append(module)
        print(f"{module:<12} {'DUMMY' if is_dummy else 'REAL':<6} {type(model).__name__:<24} {ms:>8.1f}  {weights}")
    if total > 0:  # upper bound: emotion only runs every `emotion.every_n_frames` frames in the app
        print(f"\nTotal for one face, every model on every frame: {total:.1f} ms "
              f"(~{1000 / total:.0f} FPS before camera and drawing)")

    if models.warnings:
        print("\nWarnings (the app shows these in a red bar):")
        for warning in models.warnings:
            print(f"  - {warning}")
    if args.strict and dummies:
        print(f"\nStill on a DUMMY: {', '.join(dummies)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
