"""Emotion Recognition dataset pipeline, label mappings, and data loaders.

Handles FER-2013 dataset loading, stratified train/validation splitting,
data augmentation matching technical specs (docs/members/TV3_EMOTION.md Section 3.2),
class weights calculation for handling class imbalance, and bidirectional mapping
between torchvision ImageFolder alphabetical order and canonical EMOTION_LABELS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from smartattend.common.interfaces import EMOTION_LABELS

# PyTorch ImageFolder sorts folders alphabetically:
# 0: angry, 1: disgust, 2: fear, 3: happy, 4: neutral, 5: sad, 6: surprise
IMAGEFOLDER_EMOTION_LABELS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

# Canonical ordering from interfaces.py:
# 0: angry, 1: disgust, 2: fear, 3: happy, 4: sad, 5: surprise, 6: neutral
# Mappings between ImageFolder index and Canonical index
IMAGEFOLDER_TO_CANONICAL: dict[int, int] = {
    i: EMOTION_LABELS.index(name) for i, name in enumerate(IMAGEFOLDER_EMOTION_LABELS)
}

CANONICAL_TO_IMAGEFOLDER: dict[int, int] = {
    v: k for k, v in IMAGEFOLDER_TO_CANONICAL.items()
}

# Permutation indices for tensor / array reordering
IMAGEFOLDER_TO_CANONICAL_INDICES: list[int] = [
    IMAGEFOLDER_TO_CANONICAL[i] for i in range(len(EMOTION_LABELS))
]
CANONICAL_TO_IMAGEFOLDER_INDICES: list[int] = [
    CANONICAL_TO_IMAGEFOLDER[i] for i in range(len(EMOTION_LABELS))
]


def remap_probs_to_canonical(probs: np.ndarray) -> np.ndarray:
    """Remap a probability array of shape (..., 7) from ImageFolder order to canonical EMOTION_LABELS order."""
    probs = np.asarray(probs)
    # The output at index canonical_idx comes from ImageFolder index CANONICAL_TO_IMAGEFOLDER[canonical_idx]
    canonical_indices = [CANONICAL_TO_IMAGEFOLDER[i] for i in range(len(EMOTION_LABELS))]
    return probs[..., canonical_indices]


def remap_probs_to_imagefolder(probs: np.ndarray) -> np.ndarray:
    """Remap a probability array of shape (..., 7) from canonical EMOTION_LABELS order to ImageFolder order."""
    probs = np.asarray(probs)
    imagefolder_indices = [IMAGEFOLDER_TO_CANONICAL[i] for i in range(len(EMOTION_LABELS))]
    return probs[..., imagefolder_indices]


def remap_label_to_canonical(imagefolder_idx: int) -> int:
    """Map class index from ImageFolder to canonical EMOTION_LABELS index."""
    return IMAGEFOLDER_TO_CANONICAL[int(imagefolder_idx)]


def remap_label_to_imagefolder(canonical_idx: int) -> int:
    """Map class index from canonical EMOTION_LABELS to ImageFolder index."""
    return CANONICAL_TO_IMAGEFOLDER[int(canonical_idx)]


def get_emotion_transforms(split: str = "train", img_size: int = 48) -> transforms.Compose:
    """Build data augmentation and normalization pipeline for FER-2013.

    Technical spec (docs/members/TV3_EMOTION.md 3.2):
    - MiniXception: 48x48 grayscale, crop (pad 4), flip, rotate (+-10 deg), erasing
    - ResNet-18: upsampled to 96x96, crop (pad 8), flip, rotate (+-10 deg), color jitter, erasing
    - Normalized to [-1, 1]
    """
    if split == "train":
        transform_list = [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_size, img_size)),
            transforms.RandomCrop(img_size, padding=max(4, img_size // 12), padding_mode="reflect"),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
        ]
        # ResNet18 fine-tuning benefits from subtle color jitter in brightness & contrast
        if img_size > 48:
            transform_list.append(transforms.ColorJitter(brightness=0.2, contrast=0.2))

        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), value="random"),
        ])
        return transforms.Compose(transform_list)

    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


class FER2013Dataset(Dataset):
    """Wrapper around torchvision.datasets.ImageFolder that maps targets to canonical EMOTION_LABELS."""

    def __init__(
        self,
        root_dir: str | Path,
        transform: Callable | None = None,
        remap_to_canonical: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.dataset = ImageFolder(str(self.root_dir))
        self.transform = transform
        self.remap_to_canonical = remap_to_canonical

        # Precompute canonical targets for all samples
        if self.remap_to_canonical:
            self.targets = [remap_label_to_canonical(target) for target in self.dataset.targets]
        else:
            self.targets = list(self.dataset.targets)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, _ = self.dataset.samples[index]
        image = Image.open(path).convert("L")
        target = self.targets[index]

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = transforms.functional.to_tensor(image)

        return image, target


def compute_class_weights(
    targets: Sequence[int] | np.ndarray | torch.Tensor,
    num_classes: int = len(EMOTION_LABELS),
) -> torch.Tensor:
    """Calculate balanced class weights to counteract class imbalance.

    w_c = total_samples / (num_classes * count_c)
    """
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()
    targets = np.asarray(targets, dtype=int)

    total_samples = len(targets)
    counts = np.bincount(targets, minlength=num_classes)
    counts = np.maximum(counts, 1)  # avoid div by zero

    weights = total_samples / (num_classes * counts.astype(np.float32))
    # Normalize weights so mean is 1.0
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def create_stratified_train_val_split(
    dataset: FER2013Dataset,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[Subset, Subset]:
    """Split training dataset into stratified train and validation subsets (seed 42)."""
    targets = dataset.targets
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(X=np.zeros(len(targets)), y=targets))

    train_subset = Subset(dataset, train_idx)
    val_subset = Subset(dataset, val_idx)
    return train_subset, val_subset


def get_emotion_dataloaders(
    data_dir: str | Path,
    batch_size: int = 64,
    val_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 2,
    img_size: int = 48,
) -> dict[str, DataLoader]:
    """Create train, validation, and test dataloaders for FER-2013 with canonical targets."""
    data_path = Path(data_dir)
    train_dir = data_path / "train"
    test_dir = data_path / "test"

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Train directory not found at {train_dir}")

    train_transform = get_emotion_transforms(split="train", img_size=img_size)
    eval_transform = get_emotion_transforms(split="val", img_size=img_size)

    # Base datasets
    base_train = FER2013Dataset(train_dir, transform=train_transform)
    base_val = FER2013Dataset(train_dir, transform=eval_transform)

    train_subset, _ = create_stratified_train_val_split(base_train, val_ratio=val_ratio, seed=seed)
    _, val_subset = create_stratified_train_val_split(base_val, val_ratio=val_ratio, seed=seed)

    loaders = {
        "train": DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }

    if test_dir.is_dir():
        test_dataset = FER2013Dataset(test_dir, transform=eval_transform)
        loaders["test"] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    return loaders
