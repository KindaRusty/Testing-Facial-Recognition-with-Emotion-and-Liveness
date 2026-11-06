"""Model evaluation script for emotion recognition models on the FER-2013 test set.

Computes:
- Overall Accuracy & Macro-F1
- Per-class precision, recall, and F1-score
- Row-normalized confusion matrix heatmap -> results/figures/emotion_confusion_{model}.png
- CPU inference latency benchmark (ms/image)
- Results table export -> results/tables/emotion_results.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from smartattend.common.interfaces import EMOTION_LABELS
from smartattend.emotion.dataset import FER2013Dataset, get_emotion_transforms
from smartattend.emotion.models import get_emotion_model

REPO_ROOT = Path(__file__).resolve().parents[3]


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    output_path: Path,
    model_name: str,
) -> None:
    """Plot row-normalized confusion matrix heatmap with percentage values."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Row-normalize (percentage of true class)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100

    fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
    cax = ax.matshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    fig.colorbar(cax, fraction=0.046, pad=0.04, label="Recall (%)")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([lbl.capitalize() for lbl in labels], rotation=45, ha="left", fontsize=10)
    ax.set_yticklabels([lbl.capitalize() for lbl in labels], fontsize=10)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_norm[i, j]
            count = cm[i, j]
            color = "white" if val > 50 else "black"
            ax.text(
                j, i, f"{val:.1f}%\n({count})",
                ha="center", va="center", color=color, fontsize=8
            )

    ax.set_xlabel("Predicted Emotion", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Emotion", fontsize=11, fontweight="bold")
    ax.set_title(f"Confusion Matrix (Normalized) - {model_name.capitalize()}", fontsize=12, fontweight="bold", pad=20)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[SAVED] Confusion matrix -> {output_path}")


def benchmark_cpu_latency(model: nn.Module, n_runs: int = 100) -> float:
    """Measure average single-image inference latency on CPU (in milliseconds)."""
    model_cpu = model.to("cpu").eval()
    dummy_input = torch.randn(1, 1, 48, 48)

    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _ = model_cpu(dummy_input)

    times: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model_cpu(dummy_input)
        times.append(time.perf_counter() - t0)

    avg_ms = float(np.mean(times) * 1000)
    return avg_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Emotion Recognition checkpoint on FER-2013 test set.")
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "weights" / "emotion" / "mini_xception_best.pth")
    parser.add_argument("--test_dir", type=Path, default=REPO_ROOT / "data" / "raw" / "emotion_fer2013" / "test")
    parser.add_argument("--model", type=str, default="mini_xception")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--img_size", type=int, default=None, help="Input image size (default: 96 for resnet18, 48 for mini_xception)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_fig", type=Path, default=None)
    parser.add_argument("--out_table", type=Path, default=REPO_ROOT / "results" / "tables" / "emotion_results.csv")
    args = parser.parse_args()

    device = torch.device(args.device)
    labels = list(EMOTION_LABELS)
    img_size = args.img_size if args.img_size is not None else (96 if "resnet" in args.model.lower() else 48)

    if not args.weights.is_file():
        raise FileNotFoundError(f"Checkpoint not found at: {args.weights}")
    if not args.test_dir.is_dir():
        raise FileNotFoundError(f"Test directory not found at: {args.test_dir}")

    fig_path = args.out_fig or (REPO_ROOT / "results" / "figures" / f"emotion_confusion_{args.model}.png")

    print(f"=== Evaluating {args.model.upper()} on FER-2013 Test Set ===")
    print(f"Weights: {args.weights.relative_to(REPO_ROOT)}")
    print(f"Test Directory: {args.test_dir.relative_to(REPO_ROOT)}")
    print(f"Image Resolution: {img_size}x{img_size}\n")

    # 1. Build & Load Model
    model = get_emotion_model(args.model, num_classes=len(labels), pretrained=False)
    ckpt = torch.load(args.weights, map_location="cpu")
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.to(device).eval()

    param_count = sum(p.numel() for p in model.parameters())

    # 2. Load Test Data
    eval_transform = get_emotion_transforms(split="val", img_size=img_size)
    test_dataset = FER2013Dataset(args.test_dir, transform=eval_transform, remap_to_canonical=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 3. Predict on Test Set
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())

    # 4. Compute Metrics
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    cm = confusion_matrix(all_targets, all_preds, labels=range(len(labels)))
    report = classification_report(all_targets, all_preds, target_names=labels, digits=4, output_dict=True)

    # Specific check for disgust recall (technical spec 3.3)
    recall_disgust = report.get("disgust", {}).get("recall", 0.0)

    # 5. Measure Latency
    print("Benchmarking single-image CPU latency...")
    cpu_ms = benchmark_cpu_latency(model, n_runs=100)

    print("\n--- Evaluation Results ---")
    print(f"Accuracy:         {acc * 100:.2f}%")
    print(f"Macro-F1:         {macro_f1:.4f}")
    print(f"Disgust Recall:   {recall_disgust * 100:.2f}%")
    print(f"Parameters:       {param_count:,}")
    print(f"CPU Latency:      {cpu_ms:.2f} ms/image\n")

    print(classification_report(all_targets, all_preds, target_names=labels, digits=4))

    # 6. Save Confusion Matrix
    plot_confusion_matrix(cm, labels, fig_path, args.model)

    # 7. Update/Append to emotion_results.csv
    args.out_table.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "accuracy", "macro_f1", "recall_disgust", "parameters", "ms_per_image_cpu"]
    rows = []
    if args.out_table.is_file():
        with open(args.out_table, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader if r.get("model") != args.model]

    rows.append({
        "model": args.model,
        "accuracy": f"{acc * 100:.2f}%",
        "macro_f1": f"{macro_f1:.4f}",
        "recall_disgust": f"{recall_disgust * 100:.2f}%",
        "parameters": str(param_count),
        "ms_per_image_cpu": f"{cpu_ms:.2f}",
    })

    with open(args.out_table, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[SAVED] Results table -> {args.out_table}")


if __name__ == "__main__":
    main()
