"""Real-photo evaluation of the adaptive template (issue #16 B, Member 1).

One folder per person; the photos are normal camera / phone photos (not crops):
    data/adaptive_eval/<person>/enroll/         3-8 normal photos (the registration samples)
    data/adaptive_eval/<person>/updates/        20 login photos with the changed look (hat, glasses, lighting)
    data/adaptive_eval/<person>/probes/         ~10 OTHER photos with the same changed look (never in updates/)
    data/adaptive_eval/<person>/probes_normal/  optional: other normal photos, to check the normal look gets no worse

Usage (repo root):
    python scripts/adaptive_photo_eval.py
    python scripts/adaptive_photo_eval.py --root data/adaptive_eval --threshold 0.335

Uses the app's own detector, embedder (recognition.weights) and InMemoryGallery.adapt, with the
recognition settings from configs/config.yaml. Writes results/tables/adaptive_eval.csv.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from smartattend.common.config import load_config, resolve
from smartattend.detection.mediapipe_detector import MediaPipeFaceDetector
from smartattend.recognition.inference import TorchFaceEmbedder
from smartattend.recognition.adaptive_eval import evaluate_adaptive

log = logging.getLogger("adaptive_photo_eval")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_FIELDS = ["person", "probe_set", "threshold", "mean_before", "mean_after", "gain",
              "updates_applied", "updates_offered", "n_enroll", "n_probes"]


def embed_folder(folder: Path, detector, embedder) -> list[np.ndarray]:
    """Detect the most confident face in every photo and embed its aligned crop."""
    embeddings, skipped = [], []
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        with Image.open(path) as img:
            rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))  # honours phone rotation
        faces = detector.detect(np.ascontiguousarray(rgb[:, :, ::-1]))  # the detector takes BGR frames
        if not faces:
            skipped.append(path.name)
            continue
        embeddings.append(embedder.embed(max(faces, key=lambda d: d.score).face))
    if skipped:
        log.warning("%s: no face found in %d photo(s): %s", folder, len(skipped), ", ".join(skipped))
    return embeddings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    rec = cfg["recognition"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(resolve(cfg["paths"]["data_root"]) / "adaptive_eval"))
    ap.add_argument("--threshold", type=float, default=float(rec["threshold"]))
    ap.add_argument("--results-dir", default=str(resolve(cfg["paths"]["results_root"])))
    args = ap.parse_args()

    root = Path(args.root)
    people = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not people:
        raise SystemExit(f"No person folders under {root} (see the layout at the top of this script).")

    detector = MediaPipeFaceDetector.from_config(cfg)
    embedder = TorchFaceEmbedder(resolve(rec["weights"]), cfg=cfg, device="cpu")
    settings = dict(threshold=args.threshold, metric=rec["metric"], top_k=int(rec["top_k"]),
                    min_margin=float(rec["min_margin"]))
    rows = []
    try:
        for person in people:
            sets = {name: (embed_folder(person / name, detector, embedder) if (person / name).is_dir() else [])
                    for name in ("enroll", "updates", "probes", "probes_normal")}
            if not (sets["enroll"] and sets["updates"] and sets["probes"]):
                log.warning("%s: needs enroll/, updates/ and probes/ with at least one detected face each - skipped",
                            person.name)
                continue
            for probe_set, key in (("changed", "probes"), ("normal", "probes_normal")):
                if not sets[key]:
                    continue
                r = evaluate_adaptive(sets["enroll"], sets["updates"], sets[key], **settings)
                rows.append({"person": person.name, "probe_set": probe_set, "threshold": args.threshold,
                             "mean_before": round(r["mean_before"], 4), "mean_after": round(r["mean_after"], 4),
                             "gain": round(r["gain"], 4), "updates_applied": r["updates_applied"],
                             "updates_offered": r["updates_offered"], "n_enroll": len(sets["enroll"]),
                             "n_probes": len(sets[key])})
                log.info("%-12s %-8s score %.3f -> %.3f (%+.3f)  updates applied %d/%d",
                         person.name, probe_set, r["mean_before"], r["mean_after"], r["gain"],
                         r["updates_applied"], r["updates_offered"])
    finally:
        if hasattr(detector, "close"):
            detector.close()

    if not rows:
        raise SystemExit("Nothing evaluated.")
    for probe_set in ("changed", "normal"):
        gains = [r["gain"] for r in rows if r["probe_set"] == probe_set]
        if gains:
            log.info("Mean gain over %d person(s), %s look: %+.4f", len(gains), probe_set, float(np.mean(gains)))
    out = Path(args.results_dir) / "tables" / "adaptive_eval.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()