"""Measure the real pipeline's latency per module and its FPS (issue #52, report section 4.4).

Usage:
    python scripts/benchmark_pipeline.py                          # webcam 0, 300 frames
    python scripts/benchmark_pipeline.py --source clip.mp4        # a recorded video (repeatable)
    python scripts/benchmark_pipeline.py --source 0 --frames 600 --note "demo laptop, plugged in"
    python scripts/benchmark_pipeline.py --source clip.mp4 --tile 2   # two faces per frame (side by side)

Runs exactly the app's pipeline (app/pipeline.py build_pipeline) with use_dummy_models: false,
at the app's 640x480 resolution, but without the window. Attendance and emotion logs go to a
throw-away database, so the benchmark never adds rows to app_data/smartattend.db.

Prints a table of ms per frame for each stage (mean, median, p95) and the processing FPS, and
appends one row per stage to results/tables/system_performance.csv. Emotion is averaged over all
frames, so it already includes the every_n_frames skipping; frames without a face still count.
"""

from __future__ import annotations

import argparse
import copy
import csv
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from smartattend.app.pipeline import build_pipeline
from smartattend.app.video_thread import FRAME_HEIGHT, FRAME_WIDTH
from smartattend.common.config import load_config, resolve

STAGES = ("detection", "liveness", "recognition", "emotion")
DEFAULT_OUT = "results/tables/system_performance.csv"
CSV_HEADER = ("date", "source", "frames", "frames_with_face", "max_faces", "stage", "mean_ms", "median_ms",
              "p95_ms", "fps", "dummy_modules", "cpu", "note")


def open_source(source: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        sys.exit(f"Cannot open {source!r} (camera busy, wrong index or unreadable file)")
    if source.isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return cap


def to_app_frame(frame: np.ndarray, tile: int = 1) -> np.ndarray:
    """Same frame the app processes: 640x480 (videos are resized), mirrored.

    tile > 1 puts that many copies of the frame side by side first, to test several faces at once.
    Each copy is centre-cropped to a 1/tile-wide slice of 4:3, so the faces keep their shape and size.
    """
    if tile > 1:
        h, w = frame.shape[:2]
        slice_w = min(w, round(h * FRAME_WIDTH / FRAME_HEIGHT / tile))
        x0 = (w - slice_w) // 2
        frame = np.hstack([frame[:, x0:x0 + slice_w]] * tile)
    if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.flip(frame, 1)


def summarise(samples: list[float]) -> tuple[float, float, float]:
    ordered = sorted(samples)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return statistics.fmean(samples), statistics.median(samples), p95


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="0", help="camera index or video file (default 0)")
    parser.add_argument("--frames", type=int, default=300, help="timed frames (default 300)")
    parser.add_argument("--warmup", type=int, default=15, help="untimed frames first (model warm-up, default 15)")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"CSV to append to (default {DEFAULT_OUT}); '' = none")
    parser.add_argument("--tile", type=int, default=1, help="copies of each frame side by side (2 = two faces)")
    parser.add_argument("--note", default="", help="free text stored with the rows, e.g. the laptop model")
    args = parser.parse_args()

    cfg = copy.deepcopy(load_config())
    cfg["app"]["use_dummy_models"] = False
    cfg["app"]["debug_scores_csv"] = ""
    tmp = tempfile.TemporaryDirectory()
    cfg["paths"]["database"] = str(Path(tmp.name) / "benchmark.db")  # keep the real attendance log clean

    pipeline = build_pipeline(cfg)
    dummy = [w.split(":")[0] for w in pipeline.warnings if "DUMMY" in w]
    for warning in pipeline.warnings:
        print(f"WARNING: {warning}")

    cap = open_source(args.source)
    per_stage: dict[str, list[float]] = {s: [] for s in STAGES}
    totals, with_face, max_faces, frame_idx = [], 0, 0, 0
    try:
        while len(totals) < args.frames:
            ok, frame = cap.read()
            if not ok:
                if frame_idx <= args.warmup:
                    sys.exit("The source ended before the warm-up finished")
                print(f"Source ended after {len(totals)} timed frames")
                break
            frame = to_app_frame(frame, args.tile)
            start = time.perf_counter()
            results = pipeline(frame_idx, frame)
            total_ms = (time.perf_counter() - start) * 1000.0
            if frame_idx >= args.warmup:
                totals.append(total_ms)
                for stage in STAGES:
                    per_stage[stage].append(pipeline.timings.get(stage, 0.0))
                with_face += bool(results)
                max_faces = max(max_faces, len(results))
            frame_idx += 1
    finally:
        cap.release()
        pipeline.close()
        tmp.cleanup()

    if not totals:
        sys.exit("No frames were timed")

    rows = []
    for stage, samples in [*per_stage.items(), ("total", totals)]:
        mean, median, p95 = summarise(samples)
        rows.append((stage, mean, median, p95))
    fps = 1000.0 / rows[-1][1]

    print(f"\nSource {args.source}: {len(totals)} frames, {with_face} with a face, up to {max_faces} faces at once")
    print(f"{'Stage':<12} {'mean ms':>8} {'median':>8} {'p95':>8}")
    for stage, mean, median, p95 in rows:
        print(f"{stage:<12} {mean:>8.1f} {median:>8.1f} {p95:>8.1f}")
    print(f"\nProcessing FPS (1000 / mean total): {fps:.1f}  (camera capture and drawing not included)")
    if dummy:
        print(f"Still on a DUMMY: {', '.join(dummy)} - re-run once every module is REAL")

    if args.out:
        out = resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        new = not out.exists() or out.stat().st_size == 0
        date = datetime.now().isoformat(timespec="seconds")
        cpu = platform.processor() or platform.machine()
        with open(out, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(CSV_HEADER)
            source = args.source if args.source.isdigit() else Path(args.source).name
            if args.tile > 1:
                source += f" (x{args.tile} tiled)"
            for stage, mean, median, p95 in rows:
                writer.writerow([date, source, len(totals), with_face, max_faces, stage, round(mean, 2),
                                 round(median, 2), round(p95, 2), round(fps, 1) if stage == "total" else "",
                                 ";".join(dummy), cpu, args.note])
        print(f"Appended to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
