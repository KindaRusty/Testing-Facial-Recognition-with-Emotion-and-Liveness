"""Evaluate a trained embedder on the labelled verification pairs (Member 1).

Usage (repo root):
    python -m smartattend.recognition.evaluate --weights weights/recognition/softmax_best.pth
    python -m smartattend.recognition.evaluate --weights ... --log-experiment   # also add an AUC row
    python -m smartattend.recognition.evaluate --weights ... --at-threshold 0.335 0.50

Steps: embed every unique image in the pair file once -> score each pair with the
shared similarity_score() -> ROC / AUC / EER / TPR at FPR=1% -> append rows to
results/tables/recognition_auc.csv and save results/figures/roc_<name>.png. Optional
cosine operating points are written to results/tables/recognition_operating_points.csv.

The weights file is a plain embedder state_dict. The settings needed to rebuild the
model are read from the .json next to it (written by train.py); without it, the
backbone / embedding size / input size come from configs/config.yaml.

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
import datetime
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from smartattend.common.config import load_config, resolve  # noqa: E402
from smartattend.common.metrics import l2_normalize, similarity_score  # noqa: E402
from smartattend.common.plot_style import apply_style, plot_roc, save_fig  # noqa: E402
from smartattend.recognition.dataset import (  # noqa: E402
    ImageListDataset,
    build_eval_transform,
    index_pairs,
    read_pairs,
)
from smartattend.recognition.experiments import append_experiment  # noqa: E402
from smartattend.recognition.models import EmbeddingNet  # noqa: E402

log = logging.getLogger("recognition.evaluate")
CSV_FIELDS = [
    "model", "pairs_file", "n_pairs", "metric", "auc", "eer", "tpr_at_fpr1",
    "thr_eer", "thr_fpr1", "input_size", "weights",
]
OPERATING_POINT_FIELDS = ["model", "pairs_file", "n_pairs", "metric", "threshold", "tpr", "fpr"]


def load_embedder(weights: Path, device: torch.device, cfg_rec: dict, remove_maxpool: bool):
    """Return (model, input_size, meta). meta is {} when no .json sits next to the weights."""
    state = torch.load(weights, map_location=device, weights_only=True)
    if "optimizer" in state or "model" in state:
        raise SystemExit(
            f"{weights.name} is a full training checkpoint. Pass the *_best.pth file "
            "(embedder weights only), not *_last.pth."
        )
    meta_path = weights.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if not meta:
        log.warning("No %s next to the weights: using backbone/embedding_dim/input_size from config.yaml "
                    "(pass --remove-maxpool if the model was trained with it).", meta_path.name)
    model = EmbeddingNet(
        backbone=meta.get("backbone", cfg_rec["backbone"]),
        emb_dim=meta.get("emb_dim", cfg_rec["embedding_dim"]),
        pretrained=False,
        remove_maxpool=meta.get("remove_maxpool", remove_maxpool),
    )
    model.load_state_dict(state)
    return model.to(device).eval(), int(meta.get("input_size", cfg_rec["input_size"])), meta


@torch.no_grad()
def embed_images(model, paths, input_size: int, device, batch_size: int, workers: int, transform=None) -> np.ndarray:
    ds = ImageListDataset(paths, transform or build_eval_transform(input_size))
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


def mask_condition_scores(
    clean: np.ndarray,
    masked: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
) -> dict[str, np.ndarray]:
    """Cosine scores for clean, one-masked (both orientations), and both-masked pairs."""
    return {
        "no_mask": similarity_score(clean[idx_a], clean[idx_b], "cosine"),
        "one_masked": np.concatenate(
            (
                similarity_score(masked[idx_a], clean[idx_b], "cosine"),
                similarity_score(clean[idx_a], masked[idx_b], "cosine"),
            )
        ),
        "both_masked": similarity_score(masked[idx_a], masked[idx_b], "cosine"),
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


def make_operating_point_rows(
    model: str,
    pairs_file: str,
    labels: np.ndarray,
    scores: np.ndarray,
    thresholds: list[float],
) -> list[dict[str, str | int | float]]:
    """Return cosine TPR/FPR rows, accepting pairs whose score equals threshold."""
    genuine = labels == 1
    impostor = labels == 0
    return [
        {
            "model": model,
            "pairs_file": pairs_file,
            "n_pairs": len(labels),
            "metric": "cosine",
            "threshold": threshold,
            "tpr": float(np.mean(scores[genuine] >= threshold)),
            "fpr": float(np.mean(scores[impostor] >= threshold)),
        }
        for threshold in thresholds
    ]


def save_operating_points(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OPERATING_POINT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    face_root = Path(resolve(cfg["paths"]["data_root"])) / "raw" / "face_kaggle"

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(resolve(cfg["recognition"]["weights"])))
    ap.add_argument("--pairs", default=str(face_root / "verification_pairs_val.txt"))
    ap.add_argument("--data-root", default=str(face_root))
    ap.add_argument("--name", default=None, help="label in the CSV and figure file name (default: weights file stem)")
    ap.add_argument("--results-dir", default=str(resolve(cfg["paths"]["results_root"])))
    ap.add_argument("--figure-name", default=None, help="ROC figure file name (default: roc_<name>.png)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2, help="use 0 on Windows for quick tests")
    ap.add_argument("--remove-maxpool", action="store_true", help="only needed when there is no .json next to the weights")
    ap.add_argument("--log-experiment", action="store_true", help="also append an auc_cosine row to experiments.csv")
    ap.add_argument("--max-pairs", type=int, default=0, help="smoke test: random subset of N pairs (never logged)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--at-threshold",
        nargs="+",
        type=float,
        default=None,
        metavar="COSINE_THRESHOLD",
        help="write cosine TPR/FPR at these thresholds to recognition_operating_points.csv",
    )
    args = ap.parse_args()

    weights = Path(args.weights)
    name = args.name or weights.stem
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, input_size, meta = load_embedder(weights, device, cfg["recognition"], args.remove_maxpool)
    pairs = read_pairs(args.pairs, args.data_root)
    if args.max_pairs and args.max_pairs < len(pairs):
        rng = np.random.default_rng(args.seed)
        pairs = [pairs[i] for i in rng.choice(len(pairs), size=args.max_pairs, replace=False)]
    unique, idx_a, idx_b, labels = index_pairs(pairs)
    if (labels < 0).any():
        raise SystemExit("This pair file has no labels, so AUC cannot be computed. Use verification_pairs_val.txt.")
    if len(set(labels.tolist())) < 2:
        raise SystemExit("Need both same-person and different-person pairs to compute AUC.")

    log.info("%s: %d pairs, %d unique images, input=%d, device=%s", name, len(pairs), len(unique), input_size, device)
    emb = embed_images(model, unique, input_size, device, args.batch_size, args.workers)
    views = score_views(emb[idx_a], emb[idx_b])

    results_dir = Path(args.results_dir)
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "tables" / "recognition_auc.csv"
    new_file = not csv_path.exists()

    curves = {}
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
        curves[metric] = (fpr, tpr, stats["auc"])
        log.info(
            "  %-14s AUC %.4f  EER %.4f  TPR@FPR1%% %.4f  thr@EER %s  thr@FPR1%% %s",
            metric, stats["auc"], stats["eer"], stats["tpr_at_fpr1"], row["thr_eer"], row["thr_fpr1"],
        )

    if args.at_threshold:
        operating_points_path = results_dir / "tables" / "recognition_operating_points.csv"
        operating_point_rows = make_operating_point_rows(
            name, Path(args.pairs).name, labels, views["cosine"], args.at_threshold
        )
        save_operating_points(operating_points_path, operating_point_rows)
        log.info("Saved %d operating points to %s", len(operating_point_rows), operating_points_path)

    apply_style()
    fig, _ = plot_roc(curves, title=f"ROC - {name}")
    fig_path = results_dir / "figures" / (args.figure_name or f"roc_{name}.png")
    fig_path = save_fig(fig, fig_path.name, root=fig_path.parent)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
    log.info("Appended %d rows to %s", len(rows), csv_path)
    log.info("Saved %s", fig_path)

    if args.log_experiment:
        if args.max_pairs:
            log.info("Not logged to experiments.csv (--max-pairs smoke test).")
            return
        cos = rows[0]  # "cosine" is the first view
        append_experiment(results_dir / "tables" / "experiments.csv", {
            "date": datetime.date.today().isoformat(), "member": "TV1", "module": "recognition",
            "run_name": meta.get("run_name", name), "backbone": meta.get("backbone", cfg["recognition"]["backbone"]),
            "loss": meta.get("loss", ""), "lr": meta.get("lr", ""), "batch_size": meta.get("batch_size", ""),
            "epochs": meta.get("epochs", ""), "optimizer": meta.get("optimizer", ""),
            "augmentation": meta.get("augmentation", ""), "metric_name": "auc_cosine",
            "metric_value": cos["auc"], "weights_file": weights.name,
            "notes": (f"eer={cos['eer']}; tpr@fpr1={cos['tpr_at_fpr1']}; thr_eer={cos['thr_eer']}; "
                      f"thr_fpr1={cos['thr_fpr1']}; pairs={cos['pairs_file']}; n_pairs={cos['n_pairs']}"),
        })
        log.info("Logged auc_cosine to %s", results_dir / "tables" / "experiments.csv")


if __name__ == "__main__":
    main()
