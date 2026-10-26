"""Inspect the face recognition dataset before any training decision is made.

Usage:  python scripts/inspect_face_dataset.py [--root data/raw/face_kaggle] [--sample 2000]

Reports what the plan depends on: folder layout, identity and image counts per split,
image resolution, identity overlap between splits, and the verification pair file
(pair count, label balance, paths that do not resolve). Saves a summary CSV to
results/tables/face_dataset_summary.csv for the report.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train_data", "val_data", "test_data")


def find_dir(root: Path, name: str) -> Path | None:
    """Locate a folder by name, tolerating an extra wrapper folder created by unzipping."""
    direct = root / name
    if direct.is_dir():
        return direct
    matches = sorted(p for p in root.rglob(name) if p.is_dir())
    return matches[0] if matches else None


def find_file(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_file():
        return direct
    matches = sorted(root.rglob(name))
    return matches[0] if matches else None


def list_images(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS]


def image_sizes(paths: list[Path], sample: int) -> Counter:
    chosen = random.sample(paths, min(sample, len(paths)))
    sizes: Counter = Counter()
    for p in chosen:
        with Image.open(p) as img:
            sizes[(img.width, img.height, img.mode)] += 1
    return sizes


def describe_split(split_dir: Path, sample: int) -> dict:
    identity_dirs = sorted(d for d in split_dir.iterdir() if d.is_dir())
    per_identity = [len(list_images(d)) for d in identity_dirs]
    images = [p for d in identity_dirs for p in list_images(d)]
    return {
        "identities": {d.name for d in identity_dirs},
        "n_images": len(images),
        "min_per_id": min(per_identity, default=0),
        "max_per_id": max(per_identity, default=0),
        "mean_per_id": (sum(per_identity) / len(per_identity)) if per_identity else 0.0,
        "sizes": image_sizes(images, sample) if images else Counter(),
    }


def resolve_pair_path(raw: str, root: Path, pairs_file: Path) -> Path | None:
    """Pair paths may be relative to the dataset root, to the pair file, or bare file names."""
    candidates = [root / raw, pairs_file.parent / raw]
    verification_dir = find_dir(root, "verification_data")
    if verification_dir is not None:
        candidates.append(verification_dir / Path(raw).name)
    return next((c for c in candidates if c.is_file()), None)


def describe_pairs(pairs_file: Path, root: Path) -> dict:
    labels: Counter = Counter()
    unresolved: list[str] = []
    n_rows = 0
    with open(pairs_file, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            n_rows += 1
            if len(parts) >= 3:
                labels[parts[2]] += 1
            for raw in parts[:2]:
                if resolve_pair_path(raw, root, pairs_file) is None:
                    unresolved.append(raw)
    return {"n_pairs": n_rows, "labels": labels, "unresolved": unresolved}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data" / "raw" / "face_kaggle")
    parser.add_argument("--sample", type=int, default=2000, help="images sampled per split to measure resolution")
    args = parser.parse_args()
    random.seed(42)

    root = args.root.resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset folder not found: {root}")
    print(f"=== Face dataset inspection: {root} ===\n")

    summary_rows = []
    split_ids: dict[str, set[str]] = {}
    for split in SPLITS:
        split_dir = find_dir(root, split)
        if split_dir is None:
            print(f"[MISSING] {split}/")
            continue
        info = describe_split(split_dir, args.sample)
        split_ids[split] = info["identities"]
        top_sizes = ", ".join(f"{w}x{h} {m} ({n})" for (w, h, m), n in info["sizes"].most_common(3))
        print(f"[{split}] {split_dir.relative_to(root)}")
        print(f"  identities: {len(info['identities'])} | images: {info['n_images']}")
        print(f"  images per identity: min {info['min_per_id']}, mean {info['mean_per_id']:.1f}, max {info['max_per_id']}")
        print(f"  resolution (sampled): {top_sizes}\n")
        summary_rows.append([split, len(info["identities"]), info["n_images"], info["min_per_id"],
                             f"{info['mean_per_id']:.1f}", info["max_per_id"], top_sizes])

    if "train_data" in split_ids:
        for other in ("val_data", "test_data"):
            if other in split_ids:
                shared = len(split_ids["train_data"] & split_ids[other])
                print(f"[overlap] train_data vs {other}: {shared}/{len(split_ids[other])} identities shared "
                      f"({'closed-set, as expected for classification' if shared == len(split_ids[other]) else 'check this'})")
        print()

    verification_dir = find_dir(root, "verification_data")
    if verification_dir is None:
        print("[MISSING] verification_data/")
    else:
        v_images = list_images(verification_dir)
        v_sizes = ", ".join(f"{w}x{h} {m} ({n})" for (w, h, m), n in image_sizes(v_images, args.sample).most_common(3))
        print(f"[verification_data] images: {len(v_images)} | resolution (sampled): {v_sizes}")
        summary_rows.append(["verification_data", "-", len(v_images), "-", "-", "-", v_sizes])

    for name in ("verification_pairs_val.txt", "verification_pairs_test.txt"):
        pairs_file = find_file(root, name)
        if pairs_file is None:
            print(f"[MISSING] {name}")
            continue
        info = describe_pairs(pairs_file, root)
        labels = dict(info["labels"]) or "none (unlabelled - cannot be used for AUC)"
        print(f"[{name}] pairs: {info['n_pairs']} | labels: {labels} | unresolved paths: {len(info['unresolved'])}")
        if info["unresolved"]:
            print(f"  e.g. {info['unresolved'][:3]}")
        summary_rows.append([name, "-", info["n_pairs"], "-", "-", "-", f"labels={labels}"])

    out = REPO_ROOT / "results" / "tables" / "face_dataset_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "identities", "images_or_pairs", "min_per_id", "mean_per_id", "max_per_id", "notes"])
        writer.writerows(summary_rows)
    print(f"\nSummary saved to {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
