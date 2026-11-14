"""Evaluate liveness checkpoints: APCER / BPCER / ACER / AUC, per person, and a bezel-free test.

Sets (each one is optional, missing folders are skipped):
  * self-collected crops   data/processed/spoof_self/{real,spoof}/<person>__*.jpg   -> one row per person
  * CelebA-Spoof subset     data/processed/spoof_celeba/test/{live,spoof}/*.jpg

Every set is scored twice:
  * crop=1.0  the crop exactly as the app's detector makes it
  * crop=0.6  only the central 60% of the crop, resized back. This removes the phone bezel and
              the fingers around a spoof face. A model that is right at crop=1.0 but wrong at
              crop=0.6 has learnt the phone, not the face (shortcut learning).

Note: persons that were in a checkpoint's training split are NOT held out for it; the "held_out"
column says which rows are a fair test (read from the checkpoint's val_dirs when it has them,
or pass --held-out).

Usage:
    python -m liveness.evaluate weights/liveness/mobilenetv3_best.pth checkpoints/mobilenetv3_*.pth
    python -m liveness.evaluate ckpt.pth --held-out NTK --out results/tables/liveness_eval.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from smartattend.liveness.inference import TorchLivenessChecker  # noqa: E402

CROPS = (1.0, 0.6)


def center_crop(img: Image.Image, frac: float) -> Image.Image:
    if frac >= 1.0:
        return img
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


@torch.inference_mode()
def score_files(checker, files, crop=1.0, batch=256):
    """P(real) for every image file."""
    out = []
    for i in range(0, len(files), batch):
        x = torch.stack([checker.transform(center_crop(Image.open(f).convert("RGB"), crop))
                         for f in files[i:i + batch]]).to(checker.device)
        out.append(torch.softmax(checker.model(x), 1)[:, checker.live_index].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def auc(live_scores, spoof_scores):
    """Probability that a random live face scores higher than a random spoof (Mann-Whitney)."""
    if len(live_scores) == 0 or len(spoof_scores) == 0:
        return float("nan")
    s = np.concatenate([live_scores, spoof_scores])
    ranks = np.empty(len(s))
    ranks[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    # average ranks of ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    n1 = len(live_scores)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(spoof_scores)))


def metrics(live_scores, spoof_scores, threshold):
    apcer = float((spoof_scores >= threshold).mean()) if len(spoof_scores) else float("nan")
    bpcer = float((live_scores < threshold).mean()) if len(live_scores) else float("nan")
    return {"n_live": len(live_scores), "n_spoof": len(spoof_scores), "apcer": apcer, "bpcer": bpcer,
            "acer": float(np.nanmean([apcer, bpcer])), "auc": auc(live_scores, spoof_scores)}


def self_sets(root, step):
    """{person: (live_files, spoof_files)} from <root>/{real,spoof}/<person>__*.jpg."""
    sets = defaultdict(lambda: ([], []))
    for label, idx in (("real", 0), ("spoof", 1)):
        for f in sorted((Path(root) / label).glob("*.jpg"))[::step]:
            sets[f.name.split("__")[0]][idx].append(f)
    return dict(sets)


def held_out_from(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    persons = set()
    for d in ck.get("val_dirs", []) or []:
        for f in Path(d).glob("*/*.jpg"):
            persons.add(f.name.split("__")[0])
    return persons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--self-root", default="data/processed/spoof_self")
    ap.add_argument("--celeba-test", default="data/processed/spoof_celeba/test")
    ap.add_argument("--step", type=int, default=2, help="use every Nth self-collected frame (speed)")
    ap.add_argument("--celeba-step", type=int, default=2)
    ap.add_argument("--held-out", nargs="*", default=None,
                    help="persons not used for training (default: read from the checkpoint)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/tables/liveness_eval.csv")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    people = self_sets(args.self_root, args.step) if Path(args.self_root).is_dir() else {}
    celeba = None
    if Path(args.celeba_test).is_dir():
        celeba = (sorted((Path(args.celeba_test) / "live").glob("*.jpg"))[::args.celeba_step],
                  sorted((Path(args.celeba_test) / "spoof").glob("*.jpg"))[::args.celeba_step])

    rows = []
    for ck in args.checkpoints:
        checker = TorchLivenessChecker(ck, cfg={"liveness": {"threshold": args.threshold}})
        held = set(args.held_out) if args.held_out is not None else held_out_from(ck)
        print(f"\n== {ck}  (img {checker.img_size}, held-out: {sorted(held) or 'unknown'})")
        sets = [(f"self:{p}", lf, sf, p in held) for p, (lf, sf) in sorted(people.items())]
        if celeba:
            sets.append(("celeba_test", celeba[0], celeba[1], True))
        for crop in CROPS:
            for name, lf, sf, is_held in sets:
                m = metrics(score_files(checker, lf, crop), score_files(checker, sf, crop), args.threshold)
                rows.append({"date": datetime.now().strftime("%Y-%m-%d"), "checkpoint": Path(ck).name,
                             "set": name, "held_out": is_held, "crop": crop, "threshold": args.threshold,
                             **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}})
                print(f"  crop={crop:.1f} {name:12s} {'held' if is_held else 'TRAIN'}  "
                      f"APCER={m['apcer']:.3f} BPCER={m['bpcer']:.3f} ACER={m['acer']:.3f} AUC={m['auc']:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"\nAppended {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
