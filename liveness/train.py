"""Train a liveness model.

Expected data layout (one or more roots for each split, so you can mix
public + self-collected data):

    <root>/live/*.jpg
    <root>/spoof/*.jpg

Example (v2: CelebA-Spoof subset + self-collected, NTK held out):
    python -m liveness.train \
        --train-dirs data/processed/spoof_celeba/train data/processed/spoof_split/train \
        --train-share 0.6 0.4 --epoch-size 16000 \
        --val-dirs   data/processed/spoof_celeba/val data/processed/spoof_split/val \
        --epochs 12 --note "v2 celeba+self, crop aug"

--train-share draws each epoch from the train dirs in the given proportions, so the small
self-collected set is not drowned by the public one. Validation metrics are computed per
val dir and the best epoch is the one with the lowest mean HTER over them.

Anti-shortcut augmentation: RandomResizedCrop zooms into the face, so the model often sees
spoof crops without the phone bezel / fingers around them and has to use the face itself.
Our v1 model scored APCER 0.02 on the held-out person but 0.65 once the bezel was cropped out.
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
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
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


def build_transforms(img_size, mean, std, crop_scale=(0.45, 1.0)):
    train_tf = T.Compose([
        # zoom in up to ~1.5x: removes the bezel / hand around many spoof crops (shortcut cue)
        T.RandomResizedCrop(img_size, scale=crop_scale, ratio=(0.85, 1.18), antialias=True),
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
def load_dir(d, transform):
    ds = ImageFolder(d, transform=transform)
    assert ds.class_to_idx == {"live": LIVE, "spoof": SPOOF}, (
        f"{d} must contain exactly 'live' and 'spoof' folders, got {ds.class_to_idx}"
    )
    return ds


def load_datasets(dirs, transform):
    sets = [load_dir(d, transform) for d in dirs]
    return ConcatDataset(sets), np.concatenate([np.array(s.targets) for s in sets])


def mixing_sampler(sets, shares, epoch_size):
    """Each epoch draws `epoch_size` images, a `shares[i]` fraction of them from sets[i].

    Within a set, live and spoof are drawn equally often (balances classes too)."""
    weights = []
    for ds, share in zip(sets, shares):
        t = np.array(ds.targets)
        counts = np.bincount(t, minlength=2).astype(np.float64)
        weights.append(share / 2.0 / np.maximum(counts[t], 1))
    weights = torch.tensor(np.concatenate(weights), dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=epoch_size, replacement=True)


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
    ap.add_argument("--img-size", type=int, default=112,
                    help="112 = the app's face crop size (no upsampling at inference)")
    ap.add_argument("--arch", default="mobilenetv3_small_100")
    ap.add_argument("--train-share", type=float, nargs="+", default=None,
                    help="fraction of each epoch drawn from each --train-dirs entry")
    ap.add_argument("--epoch-size", type=int, default=None,
                    help="images per epoch when --train-share is used (default: all train images)")
    ap.add_argument("--crop-scale", type=float, nargs=2, default=(0.45, 1.0))
    ap.add_argument("--threads", type=int, default=4,
                    help="torch CPU threads (4 is fastest on a hybrid-core laptop CPU)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--log-csv", default="results/tables/liveness_experiments.csv")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    model = build_model(args.arch, pretrained=True).to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    train_tf, val_tf = build_transforms(args.img_size, cfg["mean"], cfg["std"], tuple(args.crop_scale))

    train_sets = [load_dir(d, train_tf) for d in args.train_dirs]
    train_ds = ConcatDataset(train_sets)
    train_targets = np.concatenate([np.array(s.targets) for s in train_sets])
    val_sets = [load_dir(d, val_tf) for d in args.val_dirs]
    weights, counts = class_weights_from(train_targets)

    pin = device.type == "cuda"
    persistent = args.workers > 0
    if args.train_share:
        if len(args.train_share) != len(args.train_dirs):
            raise SystemExit("--train-share needs one value per --train-dirs entry")
        sampler = mixing_sampler(train_sets, args.train_share, args.epoch_size or len(train_ds))
        train_loader = DataLoader(train_ds, args.batch_size, sampler=sampler, num_workers=args.workers,
                                  pin_memory=pin, drop_last=True, persistent_workers=persistent)
        weights = torch.ones(2)  # the sampler already balances live/spoof
    else:
        train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers,
                                  pin_memory=pin, drop_last=True, persistent_workers=persistent)
    print(f"train: live={int(counts[LIVE])} spoof={int(counts[SPOOF])} "
          f"| class weights={weights.tolist()} | {len(train_loader)} batches/epoch | device={device}")
    val_loaders = [DataLoader(ds, args.batch_size, shuffle=False, num_workers=args.workers,
                              pin_memory=pin, persistent_workers=persistent) for ds in val_sets]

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
    ckpt_path = out_dir / f"{args.arch.split('_')[0]}_{run_id}.pth"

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

        per_dir = [evaluate(model, vl, val_criterion, device) for vl in val_loaders]
        m = {k: float(np.mean([d[k] for d in per_dir])) for k in per_dir[0]}
        print(f"epoch {epoch:02d}/{args.epochs} train_loss={run_loss / seen:.4f} "
              f"mean HTER={m['hter']:.4f} [{(time.time() - start) / 60:.1f} min]", flush=True)
        for d, dm in zip(args.val_dirs, per_dir):
            print(f"    {d}: acc={dm['acc']:.4f} APCER={dm['apcer']:.4f} "
                  f"BPCER={dm['bpcer']:.4f} HTER={dm['hter']:.4f}", flush=True)

        # keep best checkpoint by HTER (lower is better)
        if best is None or m["hter"] < best["hter"]:
            best, best_epoch = m, epoch
            torch.save({"state_dict": model.state_dict(),
                        "class_to_idx": {"live": LIVE, "spoof": SPOOF},
                        "mean": cfg["mean"], "std": cfg["std"],
                        "img_size": args.img_size, "arch": args.arch,
                        "epoch": epoch, "val": per_dir, "val_dirs": args.val_dirs}, ckpt_path)

    # ------------------------------------------------------ log to experiments.csv
    row = {
        "run_id": run_id,
        "model": args.arch,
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