"""Masked verification AUC table (Member 1, issue #16 scenario A).

For every checkpoint: cosine AUC on the labelled verification pairs with
    no_mask    both images clean
    one_masked the first image of each pair masked
    both_masked both images masked
Masked copies of the unique pair images are written once to --tmp-dir (fixed seed, so
every model sees identical masks) and embedded with the same embed_images() as evaluate.py.

Usage (repo root); list the baseline first, then the fine-tuned model:
    python -m smartattend.recognition.evaluate_masked \
        --weights weights/recognition/triplet_v3_best.pth weights/recognition/triplet_v3_mask_best.pth \
        --pairs data/raw/face_kaggle/verification_pairs_val.txt
Each <name>.pth needs its <name>.json next to it (written by train.py).
Writes results/tables/masked_auc.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from smartattend.common.config import load_config, resolve
from smartattend.recognition.dataset import index_pairs, load_rgb, read_pairs
from smartattend.recognition.evaluate import embed_images
from smartattend.recognition.masks import apply_mask
from smartattend.recognition.models import EmbeddingNet

log = logging.getLogger("recognition.evaluate_masked")


def write_masked_copies(paths: list[Path], out_dir: Path, seed: int) -> list[Path]:
    """Save a masked PNG for every image; the mask of image i depends only on (seed, i)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    masked = []
    for i, p in enumerate(paths):
        target = out_dir / f"{i:06d}.png"
        if not target.exists():
            apply_mask(load_rgb(p), random.Random(seed * 1_000_003 + i)).save(target)
        masked.append(target)
    return masked


def load_embedder(weights: Path, device: torch.device) -> tuple[EmbeddingNet, int]:
    meta = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
    model = EmbeddingNet(
        backbone=meta["backbone"], emb_dim=meta["emb_dim"], pretrained=False,
        remove_maxpool=meta["remove_maxpool"],
    )
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval(), meta["input_size"]


def unit(e: np.ndarray) -> np.ndarray:
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-10)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    data_root = Path(resolve(cfg["paths"]["data_root"])) / "raw" / "face_kaggle"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--pairs", default=str(data_root / "verification_pairs_val.txt"))
    p.add_argument("--data-root", default=str(data_root))
    p.add_argument("--results-dir", default=str(resolve(cfg["paths"]["results_root"])))
    p.add_argument("--tmp-dir", default="tmp_masked_pairs")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=0, help="0 is safest on Windows")
    p.add_argument("--seed", type=int, default=7, help="mask seed (separate from training)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unique, idx_a, idx_b, labels = index_pairs(read_pairs(args.pairs, args.data_root))
    if set(labels.tolist()) != {0, 1}:
        raise SystemExit("The pairs file must be labelled (use verification_pairs_val.txt).")
    masked = write_masked_copies(unique, Path(args.tmp_dir), args.seed)
    log.info("%d pairs, %d unique images, masked copies in %s", len(labels), len(unique), args.tmp_dir)

    rows = []
    for w in map(Path, args.weights):
        model, size = load_embedder(w, device)
        clean = unit(embed_images(model, unique, size, device, args.batch_size, args.workers))
        mask = unit(embed_images(model, masked, size, device, args.batch_size, args.workers))
        auc = {
            "no_mask": roc_auc_score(labels, np.sum(clean[idx_a] * clean[idx_b], axis=1)),
            "one_masked": roc_auc_score(labels, np.sum(mask[idx_a] * clean[idx_b], axis=1)),
            "both_masked": roc_auc_score(labels, np.sum(mask[idx_a] * mask[idx_b], axis=1)),
        }
        rows.append([w.stem, *(f"{auc[k]:.4f}" for k in ("no_mask", "one_masked", "both_masked"))])
        log.info("%-28s no_mask %.4f  one_masked %.4f  both_masked %.4f", w.stem, *auc.values())

    out = Path(args.results_dir) / "tables" / "masked_auc.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "no_mask", "one_masked", "both_masked"])
        writer.writerows(rows)
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()