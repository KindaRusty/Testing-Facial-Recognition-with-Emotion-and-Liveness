"""Evaluate a trained embedder on the labelled verification pairs (Member 1).

Usage (repo root):
    python -m smartattend.recognition.evaluate --weights weights/recognition/softmax_best.pth

Steps: embed every unique image in the pair file once -> score each pair with the
shared similarity_score() -> ROC / AUC / EER / TPR at FPR=1% -> append rows to
results/tables/recognition_auc.csv and save results/figures/roc_<name>.png.

Metric views reported:
  cosine         cosine similarity (threshold = a similarity, goes to config recognition.threshold)
  euclidean      euclidean distance on L2-normalised embeddings = what the app computes at runtime,
                 because FaceEmbedder.embed() returns L2-normalised vectors. For unit vectors
                 d^2 = 2 - 2*cos, so its AUC equals the cosine AUC (a built-in sanity check).
  euclidean_raw  euclidean distance on the raw, un-normalised embeddings (informational only).
Thresholds are written in natural units (similarity for cosine, distance for euclidean).

Select epochs / hyperparameters on a held-out pair set, not on this file: use
verification_pairs_val.txt only for the final reported AUC and the threshold.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from smartattend.common.metrics import l2_normalize, similarity_score  # noqa: E402
from smartattend.recognition.dataset import (  # noqa: E402
    ImageListDataset,
    build_eval_transform,
    index_pairs,
    read_pairs,
)
from smartattend.recognition.models import EmbeddingNet  # noqa: E402

# src/smartattend/recognition/evaluate.py -> parents[3] is the repository root
REPO_ROOT = Path(__file__).resolve().parents[3]
CSV_FIELDS = [
    "model", "pairs_file", "n_pairs", "metric", "auc", "eer", "tpr_at_fpr1",
    "thr_eer", "thr_fpr1", "input_size", "weights",
]


import json

def load_embedder(weights: Path, device: torch.device) -> tuple[EmbeddingNet, int]:
    meta_path = weights.with_suffix(".json")
    if not meta_path.is_file():
        raise SystemExit(f"{meta_path} not found. Keep the .json next to the .pth.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = EmbeddingNet(
        backbone=meta["backbone"],
        emb_dim=meta["emb_dim"],
        pretrained=False,
        remove_maxpool=meta["remove_maxpool"],
    )
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.to(device).eval(), int(meta["input_size"])


@torch.no_grad()
def embed_images(model, paths, input_size: int, device, batch_size: int, workers: int) -> np.ndarray:
    ds = ImageListDataset(paths, build_eval_transform(input_size))
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda"
    )
    out = np.zeros((len(paths), model.emb_dim), dtype=np.float32)
    for x, idx in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            emb = model(x.to(device, non_blocking=True))
        out[idx.numpy()] = emb.float().cpu().numpy()
    return out


def score_views(emb_a: np.ndarray, emb_b: np.ndarray) -> dict[str, np.ndarray]:
    """Scores where higher = same person, so the ROC code treats every metric alike."""
    return {
        "cosine": similarity_score(emb_a, emb_b, "cosine"),
        "euclidean": similarity_score(l2_normalize(emb_a), l2_normalize(emb_b), "euclidean"),
        "euclidean_raw": similarity_score(emb_a, emb_b, "euclidean"),
    }


def verification_metrics(labels: np.ndarray, scores: np.ndarray):
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    i_eer = int(np.nanargmin(np.abs(fpr - fnr)))
    i_1 = min(int(np.searchsorted(fpr, 0.01, side="left")), len(fpr) - 1)
    stats = {
        "auc": float(roc_auc_score(labels, scores)),
        "eer": float((fpr[i_eer] + fnr[i_eer]) / 2),
        "tpr_at_fpr1": float(tpr[i_1]),
        "thr_eer": float(thr[i_eer]),
        "thr_fpr1": float(thr[i_1]),
    }
    return stats, (fpr, tpr)


def main() -> None:
    with open(REPO_ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    face_root = REPO_ROOT / cfg["paths"]["data_root"] / "raw" / "face_kaggle"

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(REPO_ROOT / cfg["recognition"]["weights"]))
    ap.add_argument("--pairs", default=str(face_root / "verification_pairs_val.txt"))
    ap.add_argument("--data-root", default=str(face_root))
    ap.add_argument("--name", default=None, help="label in the CSV and figure file name (default: weights file stem)")
    ap.add_argument(
        "--figure-name",
        default="roc_recognition.png",
        help="ROC plot filename (default: roc_recognition.png)",
    )
    ap.add_argument("--results-dir", default=str(REPO_ROOT / cfg["paths"]["results_root"]))
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2, help="use 0 on Windows for quick tests")
    ap.add_argument("--max-pairs", type=int, default=0, help="smoke test: random subset of N pairs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    weights = Path(args.weights)
    name = args.name or weights.stem
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, input_size = load_embedder(weights, device)
    pairs = read_pairs(args.pairs, args.data_root)
    if args.max_pairs and args.max_pairs < len(pairs):
        rng = np.random.default_rng(args.seed)
        pairs = [pairs[i] for i in rng.choice(len(pairs), size=args.max_pairs, replace=False)]
    unique, idx_a, idx_b, labels = index_pairs(pairs)
    if (labels < 0).any():
        raise SystemExit("This pair file has no labels, so AUC cannot be computed. Use verification_pairs_val.txt.")
    if len(set(labels.tolist())) < 2:
        raise SystemExit("Need both same-person and different-person pairs to compute AUC.")

    print(f"{name}: {len(pairs)} pairs, {len(unique)} unique images, input={input_size}, device={device}")
    emb = embed_images(model, unique, input_size, device, args.batch_size, args.workers)
    views = score_views(emb[idx_a], emb[idx_b])

    results_dir = Path(args.results_dir)
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "tables" / "recognition_auc.csv"
    new_file = not csv_path.exists()

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    rows = []
    for metric, scores in views.items():
        stats, (fpr, tpr) = verification_metrics(labels, scores)
        sign = -1.0 if metric.startswith("euclidean") else 1.0  # score -> natural unit (distance)
        row = {
            "model": name, "pairs_file": Path(args.pairs).name, "n_pairs": len(pairs), "metric": metric,
            "auc": round(stats["auc"], 5), "eer": round(stats["eer"], 5),
            "tpr_at_fpr1": round(stats["tpr_at_fpr1"], 5),
            "thr_eer": round(sign * stats["thr_eer"], 5), "thr_fpr1": round(sign * stats["thr_fpr1"], 5),
            "input_size": input_size, "weights": weights.name,
        }
        rows.append(row)
        ax.plot(fpr, tpr, label=f"{metric} (AUC {stats['auc']:.4f})")
        print(
            f"  {metric:14s} AUC {stats['auc']:.4f}  EER {stats['eer']:.4f}  "
            f"TPR@FPR1% {stats['tpr_at_fpr1']:.4f}  thr@EER {row['thr_eer']}  thr@FPR1% {row['thr_fpr1']}"
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC - {name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig_path = results_dir / "figures" / args.figure_name
    fig.savefig(fig_path, dpi=150)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
    print(f"Appended {len(rows)} rows to {csv_path}\nSaved {fig_path}")


if __name__ == "__main__":
    main()