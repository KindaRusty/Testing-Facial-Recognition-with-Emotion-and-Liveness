"""Train the face recognition embedder (Member 1). Currently: --loss softmax.

Usage (repo root, `pip install -e .` already done):
    # local smoke test on CPU (a few batches, 50 identities; not logged to experiments.csv)
    python -m smartattend.recognition.train --epochs 1 --subset-ids 50 \
        --max-batches 5 --batch-size 32 --workers 0 --no-pretrained --ckpt-dir tmp_ckpt

    # full run on Kaggle/Colab (see notebook cell; pass --ckpt-dir "$CKPT_DIR")
    python -m smartattend.recognition.train --loss softmax --epochs 25

Defaults for backbone / embedding size / input size come from configs/config.yaml.
Files written to --ckpt-dir for a run called <run>:
    <run>_last.pth   full training state (model, optimizer, scheduler, scaler, epoch) for --resume
    <run>_best.pth   deployable weights: the embedder state_dict ONLY (team rule, docs/03 section 5)
    <run>_best.json  settings needed to rebuild the model + the run's hyperparameters
                     (keep it next to the .pth; rename both files together)
    <run>_log.csv    per-epoch loss / accuracy
A finished full run also appends one row to results/tables/experiments.csv.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from smartattend.common.config import load_config, resolve
from smartattend.recognition.dataset import (
    build_eval_transform,
    build_train_transform,
    check_same_classes,
    make_classification_dataset,
    seed_everything,
)
from smartattend.recognition.experiments import append_experiment
from smartattend.recognition.models import EmbeddingNet, SoftmaxClassifier, count_parameters

log = logging.getLogger("recognition.train")


def parse_args(cfg: dict) -> argparse.Namespace:
    rec = cfg["recognition"]
    data_root = Path(resolve(cfg["paths"]["data_root"]))
    weights_root = Path(resolve(cfg["paths"]["weights_root"]))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loss", choices=["softmax"], default="softmax")
    p.add_argument("--run-name", default=None, help="defaults to the loss name")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup-epochs", type=float, default=1.0, help="linear LR warm-up before cosine decay")
    p.add_argument("--input-size", type=int, default=rec["input_size"])
    p.add_argument("--backbone", default=rec["backbone"])
    p.add_argument("--emb-dim", type=int, default=rec["embedding_dim"])
    p.add_argument("--remove-maxpool", action="store_true", help="drop the ResNet stem maxpool (useful for 64x64)")
    p.add_argument("--no-pretrained", action="store_true", help="skip downloading ImageNet weights")
    p.add_argument("--workers", type=int, default=4, help="use 0 on Windows for quick tests")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default=str(data_root / "raw" / "face_kaggle"))
    p.add_argument("--ckpt-dir", default=str(weights_root / "recognition"))
    p.add_argument("--resume", action="store_true", help="continue from <run>_last.pth if it exists")
    p.add_argument("--subset-ids", type=int, default=0, help="smoke test: only use the first N identities")
    p.add_argument("--max-batches", type=int, default=0, help="smoke test: cap batches per epoch (train and val)")
    p.add_argument("--no-log", action="store_true", help="do not append a row to experiments.csv")
    p.add_argument("--results-dir", default=str(resolve(cfg["paths"]["results_root"])),
                   help="where results/tables/experiments.csv is written")
    return p.parse_args()


def subset_by_class(ds, n_classes: int):
    keep = [i for i, t in enumerate(ds.targets) if t < n_classes]
    return Subset(ds, keep)


@torch.no_grad()
def evaluate(model, loader, device, use_amp: bool, max_batches: int) -> float:
    """Closed-set top-1 accuracy."""
    model.eval()
    correct = total = 0
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits, _ = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    args = parse_args(cfg)
    run = args.run_name or args.loss
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # ---- data ------------------------------------------------------------
    train_base = make_classification_dataset(args.data_root, "train", build_train_transform(args.input_size))
    val_base = make_classification_dataset(args.data_root, "val", build_eval_transform(args.input_size))
    test_base = make_classification_dataset(args.data_root, "test", build_eval_transform(args.input_size))
    check_same_classes(train_base, val_base)
    check_same_classes(train_base, test_base)
    num_classes = len(train_base.classes)
    train_ds, val_ds, test_ds = train_base, val_base, test_base
    if args.subset_ids:
        train_ds = subset_by_class(train_base, args.subset_ids)
        val_ds = subset_by_class(val_base, args.subset_ids)
        test_ds = subset_by_class(test_base, args.subset_ids)

    loader_kw = dict(
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)

    # ---- model, optimiser, schedule ----------------------------------------
    embedder = EmbeddingNet(
        backbone=args.backbone,
        emb_dim=args.emb_dim,
        pretrained=not args.no_pretrained,
        remove_maxpool=args.remove_maxpool,
    )
    model = SoftmaxClassifier(embedder, num_classes).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
    )
    steps_per_epoch = len(train_loader)
    if args.max_batches:
        steps_per_epoch = min(steps_per_epoch, args.max_batches)
    total_steps = max(args.epochs * steps_per_epoch, 1)
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path, log_path = (ckpt_dir / f"{run}_{s}" for s in ("last.pth", "best.pth", "log.csv"))
    meta_path = best_path.with_suffix(".json")

    start_epoch, best_acc, best_test_acc = 0, -1.0, 0.0
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_acc = ck["epoch"] + 1, ck["best_acc"]
        best_test_acc = ck.get("best_test_acc", 0.0)
        log.info("Resumed from %s at epoch %d", last_path, start_epoch)

    log.info(
        "run=%s device=%s amp=%s classes=%d train_imgs=%d val_imgs=%d params=%s input=%d remove_maxpool=%s",
        run, device, use_amp, num_classes, len(train_ds), len(val_ds),
        f"{count_parameters(model):,}", args.input_size, args.remove_maxpool,
    )
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_acc", "lr", "seconds"])

    # ---- training loop ---------------------------------------------------
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        loss_sum = correct = seen = 0
        for i, (x, y) in enumerate(train_loader):
            if args.max_batches and i >= args.max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits, _ = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            seen += y.numel()

        val_acc = evaluate(model, val_loader, device, use_amp, args.max_batches)
        lr_now = optimizer.param_groups[0]["lr"]
        secs = time.time() - t0
        log.info(
            "epoch %d/%d  loss %.4f  train_acc %.4f  val_acc %.4f  lr %.5f  %.0fs",
            epoch + 1, args.epochs, loss_sum / max(seen, 1), correct / max(seen, 1), val_acc, lr_now, secs,
        )
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch + 1, f"{loss_sum / max(seen, 1):.5f}", f"{correct / max(seen, 1):.5f}",
                 f"{val_acc:.5f}", f"{lr_now:.6f}", f"{secs:.0f}"]
            )

        if val_acc > best_acc:
            best_acc = val_acc
            # Reported only: the best epoch is chosen by val_acc, never by test_acc.
            best_test_acc = evaluate(model, test_loader, device, use_amp, args.max_batches)
            torch.save(model.embedder.state_dict(), best_path)  # state_dict only (docs/03 section 5)
            meta = {
                "backbone": args.backbone, "emb_dim": args.emb_dim, "input_size": args.input_size,
                "remove_maxpool": args.remove_maxpool,
                "run_name": run, "loss": "ce", "label_smoothing": args.label_smoothing,
                "lr": args.lr, "batch_size": args.batch_size, "epochs": args.epochs,
                "optimizer": "sgd", "augmentation": "flip+crop+jitter", "seed": args.seed,
                "val_acc": round(val_acc, 5), "test_acc": round(best_test_acc, 5), "best_epoch": epoch + 1,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_acc": best_acc,
                "best_test_acc": best_test_acc,
                "args": vars(args),
            },
            last_path,
        )

    log.info(
        "Done. best val_acc=%.4f (test_acc at that epoch=%.4f). Deployable weights: %s",
        best_acc, best_test_acc, best_path,
    )

    smoke = bool(args.subset_ids or args.max_batches)
    if args.no_log or smoke:
        log.info("Not logged to experiments.csv (smoke test or --no-log).")
        return
    csv_path = Path(args.results_dir) / "tables" / "experiments.csv"
    append_experiment(csv_path, {
        "date": datetime.date.today().isoformat(), "member": "TV1", "module": "recognition",
        "run_name": run, "backbone": args.backbone, "loss": "ce", "lr": args.lr,
        "batch_size": args.batch_size, "epochs": args.epochs, "optimizer": "sgd",
        "augmentation": "flip+crop+jitter", "metric_name": "val_acc", "metric_value": round(best_acc, 4),
        "weights_file": best_path.name,
        "notes": (f"test_acc={best_test_acc:.4f}; input={args.input_size}; "
                  f"remove_maxpool={args.remove_maxpool}; label_smoothing={args.label_smoothing}; "
                  f"warmup_epochs={args.warmup_epochs}; seed={args.seed}"),
    })
    log.info("Logged to %s", csv_path)


if __name__ == "__main__":
    main()