"""Train the face recognition embedder (Member 1). Losses: softmax, triplet, arcface.

Usage (repo root, `pip install -e .` already done):
    # local smoke test on CPU (a few batches, 50 identities; not logged to experiments.csv)
    python -m smartattend.recognition.train --epochs 1 --subset-ids 50 \
        --max-batches 5 --batch-size 32 --workers 0 --no-pretrained --ckpt-dir tmp_ckpt

    # full run on Kaggle/Colab (see notebook cell; pass --ckpt-dir "$CKPT_DIR")
    python -m smartattend.recognition.train --loss softmax --epochs 25

    # batch-hard triplet training; generate a separate dev pair file first
    python scripts/make_dev_pairs.py
    python -m smartattend.recognition.train --loss triplet --dev-pairs data/processed/dev_pairs_val.txt

    # masked-face fine-tuning from the selected Triplet v4 checkpoint
    python -m smartattend.recognition.train --loss triplet --run-name triplet_v4_mask \
        --init-weights weights/recognition/triplet_v4_best.pth --mask-prob 0.5 \
        --lr 2e-5 --margin 0.2 --weight-decay 0 --epochs 5 --remove-maxpool --no-pretrained \
        --dev-pairs data/processed/dev_pairs_val.txt

    # ArcFace from the softmax weights, margin ramped 0 -> 0.5 over the first epochs
    python -m smartattend.recognition.train --loss arcface --init-weights softmax_best.pth \
        --lr 0.02 --label-smoothing 0 --arc-warmup-epochs 3 --dev-pairs data/processed/dev_pairs_val.txt

Defaults for backbone / embedding size / input size come from configs/config.yaml.
Files written to --ckpt-dir for a run called <run>:
    <run>_last.pth   full training state (model, optimizer, scheduler, scaler, epoch) for --resume
    <run>_best.pth   deployable weights: the embedder state_dict ONLY (team rule, docs/03 section 5)
    <run>_best.json  settings needed to rebuild the model + the run's hyperparameters
                     (keep it next to the .pth; rename both files together)
    <run>_log.csv    per-epoch loss and task-specific metrics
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

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

from smartattend.common.config import load_config, resolve
from smartattend.recognition.dataset import (
    build_eval_transform,
    build_train_transform,
    check_same_classes,
    index_pairs,
    make_classification_dataset,
    PKSampler,
    read_pairs,
    seed_everything,
)
from smartattend.recognition.evaluate import embed_images, mask_condition_scores
from smartattend.recognition.evaluate_masked import MaskedEvalTransform
from smartattend.recognition.experiments import append_experiment
from smartattend.recognition.losses import BatchHardTripletLoss
from smartattend.recognition.models import ArcFaceClassifier, EmbeddingNet, SoftmaxClassifier, count_parameters

log = logging.getLogger("recognition.train")


def parse_args(cfg: dict) -> argparse.Namespace:
    rec = cfg["recognition"]
    data_root = Path(resolve(cfg["paths"]["data_root"]))
    weights_root = Path(resolve(cfg["paths"]["weights_root"]))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loss", choices=["softmax", "triplet", "arcface"], default="softmax")
    p.add_argument("--run-name", default=None, help="defaults to the loss name")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=None, help="default: 0.1 softmax, 3e-4 triplet, 0.02 arcface")
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup-epochs", type=float, default=1.0, help="linear LR warm-up before cosine decay")
    p.add_argument("--input-size", type=int, default=rec["input_size"])
    p.add_argument("--backbone", default=rec["backbone"])
    p.add_argument("--emb-dim", type=int, default=rec["embedding_dim"])
    p.add_argument("--remove-maxpool", action="store_true", help="drop the ResNet stem maxpool (useful for 64x64)")
    p.add_argument("--mask-prob", type=float, default=0.0,
                   help="fine-tuning: probability of drawing a synthetic face mask on a training image (0 = off)")
    p.add_argument("--no-pretrained", action="store_true", help="skip downloading ImageNet weights")
    p.add_argument("--init-weights", default=None, help="load embedder weights (e.g. softmax_best.pth) before training")
    p.add_argument("--workers", type=int, default=4, help="use 0 on Windows for quick tests")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default=str(data_root / "raw" / "face_kaggle"))
    p.add_argument("--ckpt-dir", default=str(weights_root / "recognition"))
    p.add_argument("--resume", action="store_true", help="continue from <run>_last.pth if it exists")
    p.add_argument("--subset-ids", type=int, default=0, help="smoke test: only use the first N identities")
    p.add_argument("--max-batches", type=int, default=0, help="smoke test: cap batches per epoch (train and val)")
    p.add_argument("--margin", type=float, default=0.3, help="triplet margin on L2-normalised embeddings")
    p.add_argument("--p", type=int, default=32, help="triplet: identities per batch")
    p.add_argument("--k", type=int, default=4, help="triplet: images per identity per batch")
    p.add_argument("--batches-per-epoch", type=int, default=0, help="triplet: 0 = about one pass over the images")
    p.add_argument("--arc-scale", type=float, default=30.0, help="arcface: logit scale s")
    p.add_argument("--arc-margin", type=float, default=0.5, help="arcface: target angular margin m (radians)")
    p.add_argument("--arc-warmup-epochs", type=float, default=3.0,
                   help="arcface: ramp the margin linearly from 0 to --arc-margin over this many epochs")
    p.add_argument("--dev-pairs", default=None, help="triplet/arcface: labeled dev pairs used to pick the best epoch")
    p.add_argument("--dev-max-pairs", type=int, default=0, help="smoke test: only use the first N dev pairs")
    p.add_argument("--no-log", action="store_true", help="do not append a row to experiments.csv")
    p.add_argument("--results-dir", default=str(resolve(cfg["paths"]["results_root"])),
                   help="where results/tables/experiments.csv is written")
    args = p.parse_args()
    if args.lr is None:
        args.lr = {"softmax": 0.1, "triplet": 3e-4, "arcface": 0.02}[args.loss]
    return args


def subset_by_class(ds, n_classes: int):
    keep = [i for i, t in enumerate(ds.targets) if t < n_classes]
    return Subset(ds, keep)


def targets_of(ds, base) -> list[int]:
    """Class index of every position in ds (ds is `base` or a Subset of it)."""
    if isinstance(ds, Subset):
        return [base.targets[i] for i in ds.indices]
    return list(base.targets)


@torch.no_grad()
def dev_auc(model, pair_data, input_size, device, batch_size, workers, mask_seed=None) -> float:
    """Cosine AUC on held-out dev pairs, used only to select the best epoch.

    With mask_seed set (masked fine-tuning) the score is the mean AUC over no / one / both
    masked pairs, so the best epoch is not simply the one that kept the clean AUC highest.
    """
    unique, idx_a, idx_b, labels = pair_data
    model.eval()

    def unit(e):
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-10)

    clean = unit(embed_images(model, unique, input_size, device, batch_size, workers))
    if mask_seed is None:
        return float(roc_auc_score(labels, np.sum(clean[idx_a] * clean[idx_b], axis=1)))
    masked = unit(
        embed_images(model, unique, input_size, device, batch_size, workers,
                     transform=MaskedEvalTransform(input_size, mask_seed))
    )
    s = mask_condition_scores(clean, masked, idx_a, idx_b)
    return float(np.mean([
        roc_auc_score(labels, s["no_mask"]),
        roc_auc_score(np.tile(labels, 2), s["one_masked"]),
        roc_auc_score(labels, s["both_masked"]),
    ]))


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
    triplet = args.loss == "triplet"
    arcface = args.loss == "arcface"
    seed_everything(args.seed)
    augmentation = "flip+crop+jitter" + (f"+mask{args.mask_prob:g}" if args.mask_prob else "")
    dev_mask_seed = 7 if args.mask_prob > 0 else None  # masked dev score, see dev_auc()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # ---- data ------------------------------------------------------------
    train_base = make_classification_dataset(args.data_root, "train", build_train_transform(args.input_size, args.mask_prob))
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
    if triplet:
        sampler = PKSampler(
            targets_of(train_ds, train_base),
            p=args.p,
            k=args.k,
            batches_per_epoch=args.batches_per_epoch,
            seed=args.seed,
        )
        train_loader = DataLoader(train_ds, batch_sampler=sampler, **loader_kw)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)
    if triplet or arcface:
        if not args.dev_pairs:
            raise SystemExit(f"--loss {args.loss} requires --dev-pairs; generate it with scripts/make_dev_pairs.py.")
        dev_pairs = read_pairs(args.dev_pairs, args.data_root)
        if args.dev_max_pairs:
            dev_pairs = dev_pairs[:args.dev_max_pairs]
        pair_data = index_pairs(dev_pairs)
        labels = pair_data[3]
        if set(labels.tolist()) != {0, 1}:
            raise SystemExit("Dev pairs must be labeled and include both same- and different-person pairs.")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)

    # ---- model, optimiser, schedule ----------------------------------------
    embedder = EmbeddingNet(
        backbone=args.backbone,
        emb_dim=args.emb_dim,
        pretrained=not args.no_pretrained and not args.init_weights,
        remove_maxpool=args.remove_maxpool,
    )
    if args.init_weights:
        embedder.load_state_dict(torch.load(args.init_weights, map_location="cpu", weights_only=True))
        log.info("Loaded embedder weights from %s", args.init_weights)

    if triplet:
        model = embedder.to(device)
        criterion = BatchHardTripletLoss(args.margin)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        args.batch_size = sampler.p * args.k
    elif arcface:
        model = ArcFaceClassifier(embedder, num_classes, s=args.arc_scale, m=0.0).to(device)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
        )
    else:
        model = SoftmaxClassifier(embedder, num_classes).to(device)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
        )
    steps_per_epoch = len(train_loader)
    if args.max_batches:
        steps_per_epoch = min(steps_per_epoch, args.max_batches)
    total_steps = max(args.epochs * steps_per_epoch, 1)
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    arc_warmup_steps = int(args.arc_warmup_epochs * steps_per_epoch)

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

    embedder_of = (lambda m: m) if triplet else (lambda m: m.embedder)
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
        "run=%s loss=%s device=%s amp=%s classes=%d train_imgs=%d val_imgs=%d params=%s input=%d remove_maxpool=%s",
        run, args.loss, device, use_amp, num_classes, len(train_ds), len(val_ds),
        f"{count_parameters(model):,}", args.input_size, args.remove_maxpool,
    )
    if triplet:
        log.info(
            "triplet: P=%d K=%d batch=%d batches/epoch=%d margin=%.2f lr=%g dev_pairs=%d",
            sampler.p, args.k, sampler.p * args.k, len(train_loader), args.margin, args.lr, len(dev_pairs),
        )
    if arcface:
        log.info(
            "arcface: s=%g m=%g (ramp over %g epochs) lr=%g dev_pairs=%d",
            args.arc_scale, args.arc_margin, args.arc_warmup_epochs, args.lr, len(dev_pairs),
        )
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            header = (
                ["epoch", "train_loss", "d_ap", "d_an", "violating", "dev_auc", "lr", "seconds"]
                if triplet
                else ["epoch", "train_loss", "train_acc", "dev_auc", "margin", "lr", "seconds"]
                if arcface
                else ["epoch", "train_loss", "train_acc", "val_acc", "lr", "seconds"]
            )
            csv.writer(f).writerow(header)

    # ---- training loop ---------------------------------------------------
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        loss_sum = correct = seen = 0
        d_ap_sum = d_an_sum = viol_sum = 0.0
        m_now = 0.0
        for i, (x, y) in enumerate(train_loader):
            if args.max_batches and i >= args.max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if arcface:
                ramp = min(1.0, (epoch * steps_per_epoch + i) / arc_warmup_steps) if arc_warmup_steps else 1.0
                m_now = args.arc_margin * ramp
                model.head.set_margin(m_now)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                if triplet:
                    embeddings = model(x)
                elif arcface:
                    margin_logits, logits, _ = model(x, y)
                    loss = F.cross_entropy(margin_logits, y, label_smoothing=args.label_smoothing)
                else:
                    logits, _ = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)
            if triplet:
                loss, stats = criterion(embeddings, y)
                d_ap_sum += stats["d_ap"] * y.numel()
                d_an_sum += stats["d_an"] * y.numel()
                viol_sum += stats["violating"] * y.numel()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * y.numel()
            if not triplet:
                correct += (logits.argmax(1) == y).sum().item()
            seen += y.numel()
            if (i + 1) % 200 == 0:
                log.info(
                    "  epoch %d step %d/%d  loss %.4f",
                    epoch + 1, i + 1, steps_per_epoch, loss_sum / max(seen, 1),
                )

        lr_now = optimizer.param_groups[0]["lr"]
        secs = time.time() - t0
        if triplet:
            score = dev_auc(model, pair_data, args.input_size, device, 256, args.workers, dev_mask_seed)
            n = max(seen, 1)
            log.info(
                "epoch %d/%d  loss %.4f  d_ap %.3f  d_an %.3f  violating %.3f  dev_auc %.4f  lr %.6f  %.0fs",
                epoch + 1, args.epochs, loss_sum / n, d_ap_sum / n, d_an_sum / n,
                viol_sum / n, score, lr_now, secs,
            )
            row = [
                epoch + 1, f"{loss_sum / n:.5f}", f"{d_ap_sum / n:.4f}", f"{d_an_sum / n:.4f}",
                f"{viol_sum / n:.4f}", f"{score:.5f}", f"{lr_now:.6f}", f"{secs:.0f}",
            ]
        elif arcface:
            score = dev_auc(embedder_of(model), pair_data, args.input_size, device, 256, args.workers, dev_mask_seed)
            log.info(
                "epoch %d/%d  loss %.4f  train_acc %.4f  dev_auc %.4f  m %.3f  lr %.5f  %.0fs",
                epoch + 1, args.epochs, loss_sum / max(seen, 1), correct / max(seen, 1),
                score, m_now, lr_now, secs,
            )
            row = [
                epoch + 1, f"{loss_sum / max(seen, 1):.5f}", f"{correct / max(seen, 1):.5f}",
                f"{score:.5f}", f"{m_now:.3f}", f"{lr_now:.6f}", f"{secs:.0f}",
            ]
        else:
            score = evaluate(model, val_loader, device, use_amp, args.max_batches)
            log.info(
                "epoch %d/%d  loss %.4f  train_acc %.4f  val_acc %.4f  lr %.5f  %.0fs",
                epoch + 1, args.epochs, loss_sum / max(seen, 1), correct / max(seen, 1),
                score, lr_now, secs,
            )
            row = [
                epoch + 1, f"{loss_sum / max(seen, 1):.5f}", f"{correct / max(seen, 1):.5f}",
                f"{score:.5f}", f"{lr_now:.6f}", f"{secs:.0f}",
            ]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

        if score > best_acc and (not arcface or epoch >= args.arc_warmup_epochs):   
            best_acc = score
            torch.save(embedder_of(model).state_dict(), best_path)  # state_dict only (docs/03 section 5)
            meta = {
                "backbone": args.backbone, "emb_dim": args.emb_dim, "input_size": args.input_size,
                "remove_maxpool": args.remove_maxpool,
                "run_name": run, "lr": args.lr, "batch_size": args.batch_size, "epochs": args.epochs,
                "augmentation": augmentation, "seed": args.seed, "best_epoch": epoch + 1,
            }
            if triplet:
                meta.update({
                    "loss": f"triplet_m{args.margin}", "optimizer": "adam", "margin": args.margin,
                    "p": sampler.p, "k": args.k, "dev_auc": round(score, 5),
                    "init_weights": args.init_weights,
                })
            elif arcface:
                meta.update({
                    "loss": f"arcface_s{args.arc_scale:g}_m{args.arc_margin:g}", "optimizer": "sgd",
                    "arc_scale": args.arc_scale, "arc_margin": args.arc_margin,
                    "arc_warmup_epochs": args.arc_warmup_epochs, "label_smoothing": args.label_smoothing,
                    "init_weights": args.init_weights, "dev_auc": round(score, 5),
                })
            else:
                # The best epoch is chosen by val_acc, never by test_acc.
                best_test_acc = evaluate(model, test_loader, device, use_amp, args.max_batches)
                meta.update({
                    "loss": "ce", "label_smoothing": args.label_smoothing, "optimizer": "sgd",
                    "val_acc": round(score, 5), "test_acc": round(best_test_acc, 5),
                })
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

    if triplet or arcface:
        log.info("Done. best dev_auc=%.4f. Deployable weights: %s", best_acc, best_path)
    else:
        log.info(
            "Done. best val_acc=%.4f (test_acc at that epoch=%.4f). Deployable weights: %s",
            best_acc, best_test_acc, best_path,
        )

    smoke = bool(args.subset_ids or args.max_batches)
    if args.no_log or smoke:
        log.info("Not logged to experiments.csv (smoke test or --no-log).")
        return
    csv_path = Path(args.results_dir) / "tables" / "experiments.csv"
    notes = (
        f"input={args.input_size}; remove_maxpool={args.remove_maxpool}; "
        f"warmup_epochs={args.warmup_epochs}; seed={args.seed}; "
    )
    if triplet:
        notes += f"P={sampler.p}; K={args.k}; margin={args.margin}; best chosen on dev pairs" + (
            "; dev score = mean AUC of no/one/both-masked pairs" if args.mask_prob else ""
        )
    elif arcface:
        notes += (
            f"s={args.arc_scale:g}; m={args.arc_margin:g}; arc_warmup_epochs={args.arc_warmup_epochs:g}; "
            f"init={Path(args.init_weights).name if args.init_weights else 'imagenet'}; "
            f"label_smoothing={args.label_smoothing}; best chosen on dev pairs"
        )
    else:
        notes += f"test_acc={best_test_acc:.4f}; label_smoothing={args.label_smoothing}"
    append_experiment(csv_path, {
        "date": datetime.date.today().isoformat(), "member": "TV1", "module": "recognition",
        "run_name": run, "backbone": args.backbone,
        "loss": (f"triplet_m{args.margin}" if triplet
                 else f"arcface_s{args.arc_scale:g}_m{args.arc_margin:g}" if arcface else "ce"),
        "lr": args.lr,
        "batch_size": args.batch_size, "epochs": args.epochs, "optimizer": "adam" if triplet else "sgd",
        "augmentation": augmentation, "metric_name": "dev_auc_cosine" if (triplet or arcface) else "val_acc",
        "metric_value": round(best_acc, 4),
        "weights_file": best_path.name,
        "notes": notes,
    })
    log.info("Logged to %s", csv_path)


if __name__ == "__main__":
    main()