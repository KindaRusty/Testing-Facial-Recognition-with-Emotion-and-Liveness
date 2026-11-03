"""Torch inference wrappers for the recognition and emotion models (used by models_loader).

They follow each owner's training preprocessing exactly and live here until Hung
(recognition/inference.py) and Bui Tien Hung (emotion/inference.py) ship their own.
torch is imported inside each class, so importing this module never needs it.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from smartattend.common.interfaces import EMOTION_LABELS, EmotionClassifier, EmotionResult, FaceEmbedder

logger = logging.getLogger(__name__)

# Recognition training normalisation (recognition/dataset.py build_eval_transform)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Emotion training normalisation (emotion/dataset.py get_emotion_transforms)
EMOTION_MEAN = EMOTION_STD = 0.5


def torch_load(path: Path) -> Any:
    """torch.load restricted to tensors, plain data and numpy scalars (e.g. a val_f1 from sklearn)."""
    import torch

    try:
        from numpy._core.multiarray import scalar  # numpy >= 2
    except ImportError:
        from numpy.core.multiarray import scalar  # numpy 1.x (the pinned version)
    dtypes = np.dtypes
    with torch.serialization.safe_globals(
        [scalar, np.dtype, dtypes.Float64DType, dtypes.Float32DType, dtypes.Int64DType]
    ):
        return torch.load(path, map_location="cpu", weights_only=True)


class TorchFaceEmbedder(FaceEmbedder):
    """Hung's EmbeddingNet: RGB crop -> resize to input_size -> ImageNet norm -> L2-normalised 512-d.

    Model settings come from the .json that recognition/train.py writes next to the weights,
    or from config.yaml `recognition:` when it is missing.
    """

    def __init__(self, weights: str | Path, cfg_rec: dict[str, Any]):
        import torch

        from smartattend.recognition.models import EmbeddingNet

        weights = Path(weights)
        state = torch_load(weights)
        if not isinstance(state, dict) or "optimizer" in state or "model" in state:
            raise ValueError(f"{weights.name} is a full training checkpoint; use the *_best.pth embedder weights")
        meta_path = weights.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        if not meta:
            logger.warning("No %s next to the weights: using recognition settings from config.yaml", meta_path.name)
        self.input_size = int(meta.get("input_size", cfg_rec["input_size"]))
        self.model = EmbeddingNet(
            backbone=meta.get("backbone", cfg_rec["backbone"]),
            emb_dim=int(meta.get("emb_dim", cfg_rec["embedding_dim"])),
            pretrained=False,
            remove_maxpool=bool(meta.get("remove_maxpool", False)),
        )
        self.model.load_state_dict(state)
        self.model.eval()
        self._torch = torch

    def preprocess(self, face: np.ndarray) -> np.ndarray:
        """(112, 112, 3) uint8 RGB -> (3, S, S) float32, as in training (PIL bilinear resize)."""
        img = Image.fromarray(face).resize((self.input_size, self.input_size), Image.BILINEAR)
        x = (np.asarray(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    def embed(self, face: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            x = torch.from_numpy(self.preprocess(face)).unsqueeze(0)
            return torch.nn.functional.normalize(self.model(x), dim=1)[0].numpy().astype(np.float32)


class TorchEmotionClassifier(EmotionClassifier):
    """Bui Tien Hung's emotion model: RGB crop -> grey 48x48 -> (x - 0.5) / 0.5 -> 7-class softmax.

    Architecture from the checkpoint's "model_name" (else emotion.backbone), weights from
    ckpt["model_state_dict"] (or the bare state dict).
    """

    def __init__(self, weights: str | Path, cfg_emo: dict[str, Any]):
        import torch

        from smartattend.emotion.models import get_emotion_model

        ckpt = torch_load(Path(weights))
        meta = ckpt if isinstance(ckpt, dict) else {}
        labels = meta.get("labels")
        if labels is not None and tuple(labels) != EMOTION_LABELS:
            raise ValueError(f"checkpoint label order {labels} differs from EMOTION_LABELS {EMOTION_LABELS}")
        self.model_name = meta.get("model_name") or cfg_emo["backbone"]
        self.input_size = int(cfg_emo["input_size"])
        self.model = get_emotion_model(self.model_name, num_classes=len(EMOTION_LABELS), pretrained=False)
        self.model.load_state_dict(meta.get("model_state_dict", ckpt))
        self.model.eval()
        self._torch = torch

    def preprocess(self, face: np.ndarray) -> np.ndarray:
        """(112, 112, 3) uint8 RGB -> (1, S, S) float32 in [-1, 1], as in training."""
        img = Image.fromarray(face).convert("L").resize((self.input_size, self.input_size), Image.BILINEAR)
        x = (np.asarray(img, dtype=np.float32) / 255.0 - EMOTION_MEAN) / EMOTION_STD
        return x[None, :, :]

    def predict(self, face: np.ndarray) -> EmotionResult:
        torch = self._torch
        with torch.inference_mode():
            x = torch.from_numpy(self.preprocess(face)).unsqueeze(0)
            probs = torch.softmax(self.model(x), dim=1)[0].numpy().astype(np.float32)
        return EmotionResult(label=EMOTION_LABELS[int(np.argmax(probs))], probs=probs)
