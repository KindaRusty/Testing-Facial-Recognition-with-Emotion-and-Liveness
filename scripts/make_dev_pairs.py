"""Build a balanced dev pair file from val_data (Member 1, issue #13).

    python scripts/make_dev_pairs.py            # writes data/processed/dev_pairs_val.txt

Why: epochs and hyperparameters must be chosen on a pair set of their own, so that
verification_pairs_val.txt is only used for the final AUC and the final threshold.

Each identity in classification_data/val_data has (at least) two images:
  - positives: two different images of the same identity, one pair per identity;
  - negatives: one image from each of two different identities, as many as positives,
    so the file is exactly 50/50.
The seed is fixed, so the same file is rebuilt on every machine.

Line format = the verification pair files: "<image_a> <image_b> <label>", paths relative
to data/raw/face_kaggle/, label 1 = same person. Evaluate with:
    python -m smartattend.recognition.evaluate --weights <file> --pairs data/processed/dev_pairs_val.txt

Caveat: val_data uses the SAME identities as train_data (closed set), whereas the
verification pairs may involve unseen people. Dev AUC is therefore optimistic; use it
to compare epochs and settings against each other, not to quote as a result.
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from smartattend.common.config import load_config, resolve

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
log = logging.getLogger("make_dev_pairs")


def list_identities(val_dir: Path) -> dict[str, list[Path]]:
    """identity folder name -> sorted image paths (identities with fewer than 2 images are skipped)."""
    identities: dict[str, list[Path]] = {}
    for folder in sorted(p for p in val_dir.iterdir() if p.is_dir()):
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if len(images) >= 2:
            identities[folder.name] = images
    return identities


def build_pairs(identities: dict[str, list[Path]], seed: int) -> list[tuple[Path, Path, int]]:
    names = sorted(identities)
    if len(names) < 2:
        raise ValueError("Need at least two identities to build negative pairs")
    rng = random.Random(seed)

    positives = []
    for name in names:
        a, b = rng.sample(identities[name], 2)
        positives.append((a, b, 1))

    negatives: list[tuple[Path, Path, int]] = []
    seen: set[tuple[Path, Path]] = set()
    while len(negatives) < len(positives):
        n1, n2 = rng.sample(names, 2)  # two different identities
        a, b = rng.choice(identities[n1]), rng.choice(identities[n2])
        if (a, b) in seen or (b, a) in seen:
            continue
        seen.add((a, b))
        negatives.append((a, b, 0))

    pairs = positives + negatives
    rng.shuffle(pairs)  # mix the labels
    return pairs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    data_root = Path(resolve(cfg["paths"]["data_root"]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--face-root", default=str(data_root / "raw" / "face_kaggle"))
    ap.add_argument("--out", default=str(data_root / "processed" / "dev_pairs_val.txt"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    face_root = Path(args.face_root)
    val_dir = face_root / "classification_data" / "val_data"
    if not val_dir.is_dir():
        raise SystemExit(f"{val_dir} not found - download the face dataset first.")

    identities = list_identities(val_dir)
    pairs = build_pairs(identities, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for a, b, label in pairs:
            f.write(f"{a.relative_to(face_root).as_posix()} {b.relative_to(face_root).as_posix()} {label}\n")

    n_pos = sum(label for _, _, label in pairs)
    log.info("%d identities -> %d pairs (%d same, %d different), seed %d", len(identities), len(pairs),
             n_pos, len(pairs) - n_pos, args.seed)
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()