"""Masked verification AUC table (Member 1, issue #16 scenario A).

For every checkpoint: cosine AUC on the labelled verification pairs with
    no_mask    both images clean
    one_masked one image masked (both pair orientations)
    both_masked both images masked
Each image gets a deterministic synthetic mask (seeded by its pixels), so every model sees
identical masks while colours and jitter still vary across images; masked images are
created in memory and embedded with the same pipeline as evaluate.py.

Usage (repo root); list the baseline first, then the fine-tuned model:
    python -m smartattend.recognition.evaluate_masked \
        --weights weights/recognition/triplet_v4_best.pth weights/recognition/triplet_v4_masked_best.pth \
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
import zlib
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from smartattend.common.config import load_config, resolve
from smartattend.recognition.dataset import build_eval_transform, index_pairs, read_pairs
from smartattend.recognition.evaluate import embed_images, mask_condition_scores
from smartattend.recognition.masks import apply_mask
from smartattend.recognition.models import EmbeddingNet

log = logging.getLogger("recognition.evaluate_masked")


class MaskedEvalTransform:
    """Mask each image with a mask seeded by (seed, pixels), then apply the eval preprocessing.

    Same image -> same mask for every model and run; different images -> different colour / jitter,
    like training. (A single Random(seed) per image would give every image the same mask.)
    """

    def __init__(self, input_size: int, seed: int):
        self.transform = build_eval_transform(input_size)
        self.seed = seed

    def __call__(self, image):
        rng = random.Random(self.seed * 1_000_003 + zlib.crc32(image.tobytes()))
        return self.transform(apply_mask(image, rng))


def load_embedder(weights: Path, device: torch.device) -> tuple[EmbeddingNet, int]:
    meta_path = weights.with_suffix(".json")
    if not weights.is_file():
        raise FileNotFoundError(f"Recognition weights not found: {weights}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Model settings not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = EmbeddingNet(
        backbone=meta["backbone"], emb_dim=meta["emb_dim"], pretrained=False,
        remove_maxpool=meta["remove_maxpool"],
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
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
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=0, help="0 is safest on Windows")
    p.add_argument("--seed", type=int, default=7, help="mask seed (separate from training)")
    p.add_argument("--max-pairs", type=int, default=0, help="smoke test: evaluate a seeded subset")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = read_pairs(args.pairs, args.data_root)
    if args.max_pairs < 0:
        raise SystemExit("--max-pairs must be non-negative.")
    if args.max_pairs and args.max_pairs < len(pairs):
        selected = np.random.default_rng(args.seed).choice(
            len(pairs), size=args.max_pairs, replace=False
        )
        pairs = [pairs[i] for i in selected]
    unique, idx_a, idx_b, labels = index_pairs(pairs)
    if set(labels.tolist()) != {0, 1}:
        raise SystemExit("The pairs file must be labelled (use verification_pairs_val.txt).")
    log.info("%d pairs, %d unique images", len(labels), len(unique))

    rows = []
    for w in map(Path, args.weights):
        model, size = load_embedder(w, device)
        clean = unit(embed_images(model, unique, size, device, args.batch_size, args.workers))
        mask = unit(
            embed_images(
                model,
                unique,
                size,
                device,
                args.batch_size,
                args.workers,
                transform=MaskedEvalTransform(size, args.seed),
            )
        )
        del model
        auc_scores = mask_condition_scores(clean, mask, idx_a, idx_b)
        auc = {
            "no_mask": roc_auc_score(labels, auc_scores["no_mask"]),
            "one_masked": roc_auc_score(np.tile(labels, 2), auc_scores["one_masked"]),
            "both_masked": roc_auc_score(labels, auc_scores["both_masked"]),
        }
        rows.append([w.stem, *(f"{auc[k]:.4f}" for k in ("no_mask", "one_masked", "both_masked"))])
        log.info("%-28s no_mask %.4f  one_masked %.4f  both_masked %.4f", w.stem, *auc.values())

    out = Path(args.results_dir) / "tables" / "masked_auc.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "no_mask", "one_masked", "both_masked"])
        writer.writerows(rows)
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()