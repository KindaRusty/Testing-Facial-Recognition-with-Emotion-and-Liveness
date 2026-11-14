"""
Liveness dataset: merge public + self-collected faces, split train/val BY PERSON.

Splitting by person (not by frame) prevents near-identical frames of the same
face landing in both train and val, which would inflate validation accuracy.

Filenames must start with "<person_id>__" (extract_frames.py does this). Give
public-dataset subjects a prefix such as "pub012" so they never collide with
your team's IDs.

Usage:
    python liveness/dataset.py                      # prints the default split
    python liveness/dataset.py --val-person hieu    # choose the val person
    python liveness/dataset.py --loo                # list all leave-one-out folds
    python liveness/dataset.py --val-person NTK --export data/processed/spoof_split
        # writes <export>/{train,val}/{live,spoof}/*.jpg, the layout liveness/train.py reads:
        # python -m liveness.train --train-dirs data/processed/spoof_split/train
        #     --val-dirs data/processed/spoof_split/val
"""
import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

LABELS = {"real": 1, "spoof": 0}
# train.py uses torchvision ImageFolder with folders named "live" / "spoof"
EXPORT_DIRS = {1: "live", 0: "spoof"}


def collect_samples(roots):
    """Return [(path, label, person_id)] across all processed roots."""
    samples = []
    for root in roots:
        for label_name, label in LABELS.items():
            for p in sorted((Path(root) / label_name).glob("*.jpg")):
                person = p.name.split("__")[0]
                samples.append((p, label, person))
    return samples


def split_by_person(samples, val_persons=None, n_val=1, seed=0):
    """Split so that no person appears in both train and val."""
    persons = sorted({s[2] for s in samples})
    if val_persons is None:
        rng = random.Random(seed)
        val_persons = rng.sample(persons, n_val)
    val_persons = set(val_persons)
    unknown = val_persons - set(persons)
    if unknown:
        raise ValueError(f"Unknown person id(s): {unknown}. Found: {persons}")
    train = [s for s in samples if s[2] not in val_persons]
    val = [s for s in samples if s[2] in val_persons]
    assert not ({s[2] for s in train} & {s[2] for s in val}), "person leakage!"
    return train, val


def leave_one_person_out(samples):
    """Yield (held_out_person, train, val) for each person."""
    for person in sorted({s[2] for s in samples}):
        train, val = split_by_person(samples, val_persons=[person])
        yield person, train, val


class LivenessDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label, _ = self.samples[i]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def export_split(train, val, out, force=False):
    """Copy the split to <out>/{train,val}/{live,spoof}/ for liveness/train.py."""
    out = Path(out)
    for split in ("train", "val"):
        d = out / split
        if d.exists() and any(d.rglob("*.jpg")):
            if not force:
                raise SystemExit(f"{d} already has images; pass --force to replace it")
            shutil.rmtree(d)
    for split, samples in (("train", train), ("val", val)):
        for folder in EXPORT_DIRS.values():
            (out / split / folder).mkdir(parents=True, exist_ok=True)
        for path, label, _ in samples:
            shutil.copy2(path, out / split / EXPORT_DIRS[label] / Path(path).name)
    print(f"Exported -> {out}/train ({len(train)}) and {out}/val ({len(val)})")


def summarize(name, samples):
    per_person = defaultdict(lambda: [0, 0])  # [spoof, real]
    for _, label, person in samples:
        per_person[person][label] += 1
    people = ", ".join(f"{p}(real={c[1]}, spoof={c[0]})"
                       for p, c in sorted(per_person.items()))
    print(f"{name}: {len(samples)} images | {people}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["data/processed/spoof"],
                    help="processed folders to merge (self-collected + public)")
    ap.add_argument("--val-person", nargs="*", default=None)
    ap.add_argument("--loo", action="store_true")
    ap.add_argument("--export", default=None,
                    help="write the split as <export>/{train,val}/{live,spoof} for train.py")
    ap.add_argument("--force", action="store_true", help="replace an existing export")
    args = ap.parse_args()
    if args.loo and args.export:
        raise SystemExit("--export works with a single split, not --loo")

    samples = collect_samples(args.roots)
    if not samples:
        raise SystemExit("No images found. Run extract_frames.py first.")

    if args.loo:
        for person, train, val in leave_one_person_out(samples):
            print(f"\n== hold out {person} ==")
            summarize("train", train)
            summarize("val", val)
    else:
        train, val = split_by_person(samples, val_persons=args.val_person)
        summarize("train", train)
        summarize("val", val)
        if args.export:
            export_split(train, val, args.export, force=args.force)


if __name__ == "__main__":
    main()