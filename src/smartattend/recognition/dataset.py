"""Datasets and transforms for face recognition (Member 1).

Layout expected under data/raw/face_kaggle/ (see scripts/inspect_face_dataset.py):
    classification_data/{train_data,val_data,test_data}/<identity>/<image>.jpg
    verification_data/<image>.jpg
    verification_pairs_val.txt   (labelled pairs, used for AUC)
    verification_pairs_test.txt  (unlabelled)

Everything here takes explicit arguments (paths, input_size) so it stays easy to
test. The training script reads the values from configs/config.yaml and passes
them in - never hard-code them in this file.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from smartattend.recognition.masks import RandomMask

# The backbone is initialised from ImageNet, so inputs use ImageNet statistics.
# inference.py MUST use build_eval_transform() so training and runtime match.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_train_transform(input_size: int, mask_prob: float = 0.0) -> T.Compose:
    """Light augmentation. No vertical flip (faces are never upside down).

    mask_prob > 0 draws a synthetic face mask first (masked-face fine-tuning, issue #16 A).
    """
    if not 0.0 <= mask_prob <= 1.0:
        raise ValueError(f"mask_prob must be between 0 and 1, got {mask_prob}")
    mask = [RandomMask(mask_prob)] if mask_prob > 0 else []
    return T.Compose(
        mask
        + [
            T.RandomResizedCrop(input_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_eval_transform(input_size: int) -> T.Compose:
    return T.Compose(
        [
            T.Resize((input_size, input_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


# --------------------------------------------------------------------------- #
# Closed-set classification (Softmax / ArcFace / Triplet training)
# --------------------------------------------------------------------------- #
def make_classification_dataset(face_root: str | Path, split: str, transform) -> ImageFolder:
    """split is 'train', 'val' or 'test'. Class index = sorted identity folder name."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"split must be train/val/test, got {split!r}")
    folder = Path(face_root) / "classification_data" / f"{split}_data"
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found - did the dataset download and unzip?")
    return ImageFolder(str(folder), transform=transform)


def check_same_classes(train_ds: ImageFolder, other_ds: ImageFolder) -> None:
    """Class indices must mean the same identity in train and val/test."""
    if train_ds.classes != other_ds.classes:
        raise ValueError("Train and eval datasets have different identity folders")


# --------------------------------------------------------------------------- #
# P x K batches for triplet training
# --------------------------------------------------------------------------- #
class PKSampler(Sampler[list[int]]):
    """Yield batches containing P identities and K images per identity.

    Identities with fewer than K images are sampled with replacement. Pass this
    as ``batch_sampler`` to a DataLoader, not as its ``sampler``.
    """

    def __init__(
        self,
        targets: Sequence[int],
        p: int = 32,
        k: int = 4,
        batches_per_epoch: int = 0,
        seed: int = 42,
    ):
        if p < 2:
            raise ValueError(f"p must be at least 2, got {p}")
        if k < 2:
            raise ValueError(f"k must be at least 2, got {k}")
        if batches_per_epoch < 0:
            raise ValueError(f"batches_per_epoch must be non-negative, got {batches_per_epoch}")

        by_class: dict[int, list[int]] = defaultdict(list)
        for position, label in enumerate(targets):
            by_class[label].append(position)
        if len(by_class) < 2:
            raise ValueError("targets must contain at least two identities")

        self.by_class = dict(by_class)
        self.classes = list(self.by_class)
        self.p = min(p, len(self.classes))
        self.k = k
        self.n_batches = batches_per_epoch or max(len(targets) // (self.p * k), 1)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.n_batches):
            batch = []
            for identity in self.rng.sample(self.classes, self.p):
                images = self.by_class[identity]
                if len(images) >= self.k:
                    batch.extend(self.rng.sample(images, self.k))
                else:
                    batch.extend(self.rng.choices(images, k=self.k))
            yield batch


# --------------------------------------------------------------------------- #
# Verification pairs (AUC / EER / threshold selection)
# --------------------------------------------------------------------------- #
def _resolve(face_root: Path, rel: str) -> Path:
    """Pair files may store paths relative to face_root or to verification_data/."""
    candidates = [
        face_root / rel,
        face_root / "verification_data" / rel,
        face_root / "verification_data" / Path(rel).name,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Cannot resolve pair image {rel!r} under {face_root}")


def read_pairs(pairs_file: str | Path, face_root: str | Path) -> list[tuple[Path, Path, int]]:
    """Parse a pairs file into (path_a, path_b, label). label is -1 if the file is unlabelled.

    Accepts space- or comma-separated lines and skips a header line if present.
    Check the real format with: head data/raw/face_kaggle/verification_pairs_val.txt
    """
    face_root = Path(face_root)
    pairs: list[tuple[Path, Path, int]] = []
    with open(pairs_file, encoding="utf-8") as f:
        for line in f:
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            label = -1
            if len(parts) >= 3:
                try:
                    label = int(parts[2])
                except ValueError:
                    continue  # header row such as "img1,img2,label"
            pairs.append((_resolve(face_root, parts[0]), _resolve(face_root, parts[1]), label))
    return pairs


def index_pairs(pairs: list[tuple[Path, Path, int]]):
    """Deduplicate images so evaluate.py embeds each image once.

    Returns (unique_paths, idx_a, idx_b, labels): idx_a[i] / idx_b[i] index into
    unique_paths for pair i; labels is an int array (-1 if unlabelled).
    """
    lookup: dict[Path, int] = {}
    unique: list[Path] = []
    idx_a, idx_b, labels = [], [], []
    for a, b, y in pairs:
        for p in (a, b):
            if p not in lookup:
                lookup[p] = len(unique)
                unique.append(p)
        idx_a.append(lookup[a])
        idx_b.append(lookup[b])
        labels.append(y)
    return unique, np.array(idx_a), np.array(idx_b), np.array(labels)


class ImageListDataset(Dataset):
    """Yields (image_tensor, index) so embeddings can be put back in order."""

    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        return self.transform(load_rgb(self.paths[i])), i