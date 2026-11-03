"""Inference pipeline and classifier for emotion recognition models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from smartattend.common.interfaces import (
    EMOTION_LABELS,
    EmotionClassifier,
    EmotionResult,
)
from smartattend.emotion.dataset import (
    IMAGEFOLDER_EMOTION_LABELS,
    remap_probs_to_canonical,
)
from smartattend.emotion.models import get_emotion_model

EMOTION_MEAN = 0.5
EMOTION_STD = 0.5


def ema_smooth(
    prev_probs: np.ndarray | None,
    new_probs: np.ndarray,
    alpha: float = 0.3,
) -> np.ndarray:
    """Apply exponential moving average (EMA) smoothing to probability distributions.

    Formula: p = (1 - alpha) * p_prev + alpha * p_new.
    With default alpha=0.3: p = 0.7 * p_prev + 0.3 * p_new.
    """
    new = np.asarray(new_probs, dtype=np.float32)
    if prev_probs is None:
        return new.copy()

    prev = np.asarray(prev_probs, dtype=np.float32)
    smoothed = (1.0 - alpha) * prev + alpha * new
    total = smoothed.sum()
    if total > 0:
        smoothed /= total
    return smoothed.astype(np.float32)


class TorchEmotionClassifier(EmotionClassifier):
    """Emotion classifier for trained PyTorch backbones (ResNet-18 or mini-Xception).

    Preprocesses RGB crops to grayscale, resizes to the training resolution,
    normalizes to [-1, 1], and evaluates under torch.inference_mode.
    """

    def __init__(
        self,
        weights: str | Path,
        cfg_emo: dict[str, Any] | None = None,
        device: str = "cpu",
    ) -> None:
        cfg_emo = cfg_emo or {}
        self.device = torch.device(device)

        ckpt = torch.load(Path(weights), map_location=self.device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

        self.model_name: str = (
            (ckpt.get("model_name") if isinstance(ckpt, dict) else None)
            or cfg_emo.get("backbone")
            or "resnet18"
        )

        self.input_size = int(
            ckpt.get("img_size", cfg_emo.get("input_size", 96 if self.model_name == "resnet18" else 48))
            if isinstance(ckpt, dict)
            else cfg_emo.get("input_size", 48)
        )

        labels = ckpt.get("labels") if isinstance(ckpt, dict) else None
        if labels and tuple(labels) not in (EMOTION_LABELS, IMAGEFOLDER_EMOTION_LABELS):
            raise ValueError(f"checkpoint label order {labels} differs from EMOTION_LABELS {EMOTION_LABELS}")
        self._remap_from_imagefolder = tuple(labels) == IMAGEFOLDER_EMOTION_LABELS if labels else False

        self.model = get_emotion_model(self.model_name, num_classes=len(EMOTION_LABELS), pretrained=False)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def preprocess(self, face: np.ndarray) -> np.ndarray:
        """Preprocess (112, 112, 3) RGB face crop to (1, S, S) float32 in [-1, 1]."""
        img = Image.fromarray(face).convert("L").resize((self.input_size, self.input_size), Image.BILINEAR)
        x = (np.asarray(img, dtype=np.float32) / 255.0 - EMOTION_MEAN) / EMOTION_STD
        return x[None, :, :]

    def predict(self, face: np.ndarray) -> EmotionResult:
        """Predict emotion from an aligned RGB face crop."""
        with torch.inference_mode():
            tensor = torch.from_numpy(self.preprocess(face)).unsqueeze(0).to(self.device)
            probs = torch.softmax(self.model(tensor), dim=1)[0].cpu().numpy().astype(np.float32)

        if self._remap_from_imagefolder:
            probs = remap_probs_to_canonical(probs)

        return EmotionResult(label=EMOTION_LABELS[int(np.argmax(probs))], probs=probs)
