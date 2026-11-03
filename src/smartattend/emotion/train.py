"""Training pipeline for emotion recognition models on FER-2013.

Supports:
- MiniXception (trained from scratch)
- ResNet-18 (fine-tuned)
- Stratified validation splitting (seed 42)
- Class weighting in CrossEntropyLoss to address class imbalance
- Adam optimizer and ReduceLROnPlateau learning rate scheduler
- Mixed precision training (AMP autocast)
- Macro-F1 checkpoint selection
- Automatic logging to results/tables/experiments.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from smartattend.common.interfaces import EMOTION_LABELS
from smartattend.emotion.dataset import (
    compute_class_weights,
    get_emotion_dataloaders,
)
from smartattend.emotion.models import get_emotion_model

REPO_ROOT = Path(__file__).resolve().parents[3]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    dry_run: bool = False,
) -> tuple[float, float, float]:
    """Train for one epoch, returning average loss, accuracy, and macro-F1."""
    model.train()
    running_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    for i, (images, targets) in enumerate(dataloader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.detach().cpu().numpy())

        if dry_run and i >= 2:
            break

    total = len(all_targets) if all_targets else 1
    epoch_loss = running_loss / total
    epoch_acc = accuracy_score(all_targets, all_preds) if all_targets else 0.0
    epoch_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0) if all_targets else 0.0

    return epoch_loss, epoch_acc, epoch_f1


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    dry_run: bool = False,
) -> tuple[float, float, float]:
    """Evaluate for one epoch, returning average loss, accuracy, and macro-F1."""
    model.eval()
    running_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    for i, (images, targets) in enumerate(dataloader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.cpu().numpy())

        if dry_run and i >= 2:
            break

    total = len(all_targets) if all_targets else 1
    val_loss = running_loss / total
    val_acc = accuracy_score(all_targets, all_preds) if all_targets else 0.0
    val_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0) if all_targets else 0.0

    return val_loss, val_acc, val_f1


def plot_training_curves(history: list[dict], output_path: Path, model_name: str) -> None:
    """Plot Loss and Macro-F1 curves over epochs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_f1 = [h["train_f1"] for h in history]
    val_f1 = [h["val_f1"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    # Loss plot
    ax1.plot(epochs, train_loss, label="Train Loss", color="#2b5c8f", lw=2, marker="o", markersize=5)
    ax1.plot(epochs, val_loss, label="Val Loss", color="#e27c38", lw=2, marker="s", markersize=5)
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("CrossEntropy Loss", fontsize=11)
    ax1.set_title(f"{model_name.capitalize()} - Loss Curve", fontsize=12, fontweight="bold")
    if len(epochs) <= 15:
        ax1.set_xticks(epochs)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    # Macro-F1 plot
    ax2.plot(epochs, train_f1, label="Train Macro-F1", color="#2b5c8f", lw=2, marker="o", markersize=5)
    ax2.plot(epochs, val_f1, label="Val Macro-F1", color="#2ca02c", lw=2, marker="s", markersize=5)
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Macro-F1", fontsize=11)
    ax2.set_title(f"{model_name.capitalize()} - Macro-F1 Curve", fontsize=12, fontweight="bold")
    if len(epochs) <= 15:
        ax2.set_xticks(epochs)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[SAVED] Training curves -> {output_path}")


def log_experiment_entry(
    model_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    val_f1: float,
    val_acc: float,
    weights_path: Path,
    notes: str,
    optimizer_name: str = "Adam",
    label_smoothing: float = 0.0,
    img_size: int = 48,
) -> None:
    """Append run entry to results/tables/experiments.csv following team conventions."""
    exp_file = REPO_ROOT / "results" / "tables" / "experiments.csv"
    headers = [
        "date", "member", "module", "run_name", "backbone", "loss",
        "lr", "batch_size", "epochs", "optimizer", "augmentation",
        "metric_name", "metric_value", "weights_file", "notes"
    ]

    exp_file.parent.mkdir(parents=True, exist_ok=True)
    file_exists = exp_file.is_file()

    loss_desc = f"weighted_ce_ls{label_smoothing}" if label_smoothing > 0 else "weighted_ce"
    aug_desc = "crop_flip_rot10_jitter_erasing" if img_size > 48 else "crop_flip_rot10_erasing"

    with open(exp_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)
        writer.writerow([
            datetime.date.today().isoformat(),
            "Hung (TV3)",
            "emotion",
            f"fer2013_{model_name}",
            model_name,
            loss_desc,
            str(lr),
            str(batch_size),
            str(epochs),
            optimizer_name,
            aug_desc,
            "macro_f1",
            f"{val_f1:.4f}",
            str(weights_path.relative_to(REPO_ROOT)),
            notes,
        ])
    print(f"[LOGGED] Experiment recorded in {exp_file.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FER-2013 emotion recognition model.")
    parser.add_argument("--data_dir", type=Path, default=REPO_ROOT / "data" / "raw" / "emotion_fer2013")
    parser.add_argument("--model", type=str, default="mini_xception", choices=["mini_xception", "resnet18"])
    parser.add_argument("--epochs", type=int, default=None, help="Default: 60 for mini_xception, 30 for resnet18")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="Base learning rate (head LR for ResNet18)")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--img_size", type=int, default=None, help="Input size (default: 48 for mini_xception, 96 for resnet18)")
    parser.add_argument("--label_smoothing", type=float, default=None, help="Default: 0.1 for resnet18, 0.0 for mini_xception")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "weights" / "emotion")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="Quick 2-batch smoke test")
    args = parser.parse_args()

    # Defaults by model type
    if args.epochs is None:
        args.epochs = 30 if args.model == "resnet18" else 60
    if args.img_size is None:
        args.img_size = 96 if args.model == "resnet18" else 48
    if args.label_smoothing is None:
        args.label_smoothing = 0.1 if args.model == "resnet18" else 0.0

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting Training for {args.model.upper()} on device: {device} ===")
    print(f"Image Size: {args.img_size}x{args.img_size} | Epochs: {args.epochs} | Batch Size: {args.batch_size}")
    print(f"Label Smoothing: {args.label_smoothing}\n")

    # 1. Load Data
    print("Loading datasets and setting up stratified validation split...")
    loaders = get_emotion_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        num_workers=args.num_workers if device.type == "cuda" else 0,
        img_size=args.img_size,
    )

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # Compute class weights from training dataset targets to counter class imbalance
    train_targets = [train_loader.dataset.dataset.targets[idx] for idx in train_loader.dataset.indices]
    class_weights = compute_class_weights(train_targets, num_classes=len(EMOTION_LABELS)).to(device)
    print(f"Computed Class Weights for 7 classes:\n{class_weights.cpu().numpy().round(3)}\n")

    # 2. Build Model
    model = get_emotion_model(args.model, num_classes=len(EMOTION_LABELS)).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model} | Trainable Parameters: {param_count:,}\n")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    if args.model == "resnet18":
        # Layer-wise learning rate: 1e-4 backbone features, 1e-3 classification head
        backbone_params = list(model.features.parameters())
        head_params = list(model.classifier.parameters())
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.lr * 0.1},
                {"params": head_params, "lr": args.lr},
            ],
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
        optimizer_name = "AdamW (Layer-wise LR)"
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
        )
        optimizer_name = "Adam"

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path = args.output_dir / f"{args.model}_best.pth"
    last_weights_path = args.output_dir / f"{args.model}_last.pth"

    best_val_f1 = 0.0
    best_val_acc = 0.0
    history: list[dict] = []

    print(f"Beginning training for {args.epochs} epochs...")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, dry_run=args.dry_run
        )
        val_loss, val_acc, val_f1 = evaluate_epoch(
            model, val_loader, criterion, device, dry_run=args.dry_run
        )

        current_lr = optimizer.param_groups[0]["lr"]
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_f1)
        else:
            scheduler.step()
        epoch_dur = time.time() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_f1": train_f1,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "lr": current_lr,
        })

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_name": args.model,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": val_f1,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "class_weights": class_weights.cpu(),
                "labels": list(EMOTION_LABELS),
            }, best_weights_path)

        # Save last checkpoint
        torch.save({
            "epoch": epoch,
            "model_name": args.model,
            "model_state_dict": model.state_dict(),
            "val_f1": val_f1,
            "val_acc": val_acc,
        }, last_weights_path)

        star = " * (Best)" if is_best else ""
        print(f"Epoch {epoch:02d}/{args.epochs:02d} [{epoch_dur:.1f}s] - "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}%, F1: {train_f1:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%, F1: {val_f1:.4f} (lr={current_lr:.1e}){star}")

    total_time = time.time() - start_time
    print(f"\nTraining Complete in {total_time/60:.2f} minutes.")
    print(f"Best Validation Macro-F1: {best_val_f1:.4f} (Acc: {best_val_acc*100:.2f}%)")
    print(f"Best weights saved to: {best_weights_path}")

    # Save History CSV
    history_csv = REPO_ROOT / "results" / "tables" / f"{args.model}_training_history.csv"
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(history_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"[SAVED] Training history -> {history_csv}")

    # Plot Curves
    curve_fig = REPO_ROOT / "results" / "figures" / f"{args.model}_training_curve.png"
    plot_training_curves(history, curve_fig, args.model)

    # Log to experiments.csv
    log_experiment_entry(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_f1=best_val_f1,
        val_acc=best_val_acc,
        weights_path=best_weights_path,
        notes=f"stratified val split (seed={args.seed}), img_size={args.img_size}",
        optimizer_name=optimizer_name,
        label_smoothing=args.label_smoothing,
        img_size=args.img_size,
    )


if __name__ == "__main__":
    main()
