"""Inference pipeline and classifier for emotion recognition models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None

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

    Formula: p = (1 - alpha) * p_prev + alpha * new_probs.
    With default alpha=0.3: p = 0.7 * p_prev + 0.3 * new_probs.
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


def apply_neutral_gate(
    probs: np.ndarray,
    threshold: float = 0.12,
    labels: tuple[str, ...] = EMOTION_LABELS,
) -> str:
    """Return argmax label, falling back to 'neutral' when top is sad/angry with margin < threshold."""
    top = int(np.argmax(probs))
    if labels[top] in ("sad", "angry") and float(probs[top] - probs[labels.index("neutral")]) < threshold:
        return "neutral"
    return labels[top]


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
        if torch is None:
            raise ImportError("PyTorch is required to use TorchEmotionClassifier")
        cfg_emo = cfg_emo or {}
        self.device = torch.device(device)
        self.center_crop_ratio = float(cfg_emo.get("center_crop_ratio", 0.56))

        ckpt = torch.load(Path(weights), map_location=self.device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

        ckpt_meta = ckpt if isinstance(ckpt, dict) else {}
        is_mini = "mini" in str(weights).lower()
        self.model_name = "mini_xception" if is_mini else ckpt_meta.get("model_name") or cfg_emo.get("backbone", "resnet18")
        self.input_size = 48 if is_mini else int(ckpt_meta.get("img_size") or cfg_emo.get("input_size", 96))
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
        if 0.0 < self.center_crop_ratio < 1.0:
            h, w = face.shape[:2]
            ch, cw = int(round(h * self.center_crop_ratio)), int(round(w * self.center_crop_ratio))
            face = face[(h - ch) // 2 : (h - ch) // 2 + ch, (w - cw) // 2 : (w - cw) // 2 + cw]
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
