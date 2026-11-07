"""Train a first liveness model.

Expected data layout (one or more roots for each split, so you can mix
public + self-collected data):

    <root>/live/*.jpg
    <root>/spoof/*.jpg

Example:
    python -m liveness.train \
        --train-dirs data/public/train data/self/train \
        --val-dirs   data/public/val   data/self/val \
        --epochs 20
"""
import argparse
import csv
import io
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from liveness.models import build_model

LIVE, SPOOF = 0, 1


# ---------------------------------------------------------------- augmentation
class RandomJPEG:
    """Re-encode the image as JPEG with a random quality (simulates compression)."""

    def __init__(self, quality=(40, 95), p=0.3):
        self.quality, self.p = quality, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def build_transforms(img_size, mean, std):
    train_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        # light blur only: strong blur would destroy moire / print texture cues
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.2),
        RandomJPEG(quality=(40, 95), p=0.3),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    val_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_tf, val_tf


# ------------------------------------------------------------------------ data
def load_datasets(dirs, transform):
    sets = []
    for d in dirs:
        ds = ImageFolder(d, transform=transform)
        assert ds.class_to_idx == {"live": LIVE, "spoof": SPOOF}, (
            f"{d} must contain exactly 'live' and 'spoof' folders, got {ds.class_to_idx}"
        )
        sets.append(ds)
    return ConcatDataset(sets), np.concatenate([np.array(s.targets) for s in sets])


def class_weights_from(targets):
    counts = np.bincount(targets, minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1))  # inverse frequency
    return torch.tensor(weights), counts


# --------------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    preds, labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += criterion(out, y).item() * x.size(0)
        n += x.size(0)
        preds.append(out.argmax(1).cpu())
        labels.append(y.cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()

    spoof, live = labels == SPOOF, labels == LIVE
    # APCER: spoof accepted as live; BPCER: live rejected as spoof
    apcer = float((preds[spoof] == LIVE).mean()) if spoof.any() else 0.0
    bpcer = float((preds[live] == SPOOF).mean()) if live.any() else 0.0
    return {
        "loss": total_loss / max(n, 1),
        "acc": float((preds == labels).mean()),
        "apcer": apcer,
        "bpcer": bpcer,
        "hter": (apcer + bpcer) / 2,
    }


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dirs", nargs="+", required=True)
    ap.add_argument("--val-dirs", nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=20)  # 15-20 per the plan
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--log-csv", default="experiments.csv")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(pretrained=True).to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    train_tf, val_tf = build_transforms(args.img_size, cfg["mean"], cfg["std"])

    train_ds, train_targets = load_datasets(args.train_dirs, train_tf)
    val_ds, _ = load_datasets(args.val_dirs, val_tf)
    weights, counts = class_weights_from(train_targets)
    print(f"train: live={int(counts[LIVE])} spoof={int(counts[SPOOF])} "
          f"| class weights={weights.tolist()} | device={device}")

    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    val_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"mobilenetv3_v1_{run_id}.pth"

    best, best_epoch = None, -1
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item() * x.size(0)
            seen += x.size(0)
        scheduler.step()

        m = evaluate(model, val_loader, val_criterion, device)
        print(f"epoch {epoch:02d}/{args.epochs} train_loss={run_loss / seen:.4f} "
              f"val_loss={m['loss']:.4f} acc={m['acc']:.4f} "
              f"APCER={m['apcer']:.4f} BPCER={m['bpcer']:.4f} HTER={m['hter']:.4f}")

        # keep best checkpoint by HTER (lower is better)
        if best is None or m["hter"] < best["hter"]:
            best, best_epoch = m, epoch
            torch.save({"state_dict": model.state_dict(),
                        "class_to_idx": {"live": LIVE, "spoof": SPOOF},
                        "mean": cfg["mean"], "std": cfg["std"],
                        "img_size": args.img_size}, ckpt_path)

    # ------------------------------------------------------ log to experiments.csv
    row = {
        "run_id": run_id,
        "model": "mobilenetv3_small_100",
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "img_size": args.img_size,
        "train_dirs": ";".join(args.train_dirs),
        "val_dirs": ";".join(args.val_dirs),
        "n_live": int(counts[LIVE]),
        "n_spoof": int(counts[SPOOF]),
        "best_epoch": best_epoch,
        "val_acc": round(best["acc"], 4),
        "val_apcer": round(best["apcer"], 4),
        "val_bpcer": round(best["bpcer"], 4),
        "val_hter": round(best["hter"], 4),
        "train_minutes": round((time.time() - start) / 60, 1),
        "checkpoint": str(ckpt_path),
        "note": args.note,
    }
    log = Path(args.log_csv)
    new_file = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            w.writeheader()
        w.writerow(row)
    print(f"\nSaved best model (epoch {best_epoch}) -> {ckpt_path}")
    print(f"Logged run -> {log}")
    print("Next: upload the .pth file to Drive.")


if __name__ == "__main__":
    main()