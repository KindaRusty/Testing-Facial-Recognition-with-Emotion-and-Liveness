"""Torch inference wrapper for the recognition model (used by models_loader).

It follows Hung's training preprocessing exactly and lives here until recognition/inference.py
exists (emotion already has smartattend.emotion.inference). torch is imported inside the
functions, so importing this module never needs it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from smartattend.common.interfaces import FaceEmbedder

# Recognition training normalisation (recognition/dataset.py build_eval_transform)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def torch_load(path: Path) -> Any:
    """torch.load restricted to tensors, plain data and numpy scalars (e.g. a val_f1 from sklearn)."""
    import torch

    try:
        from numpy._core.multiarray import scalar  # numpy >= 2
    except ImportError:
        from numpy.core.multiarray import scalar  # numpy 1.x (the pinned version)
    dtypes = np.dtypes
    # add_safe_globals exists since torch 2.4 (the version in docs/01_SETUP_MOI_TRUONG.md);
    # the safe_globals() context manager needs 2.5, so on 2.4.1 every real model fell back to the dummy
    torch.serialization.add_safe_globals(
        [scalar, np.dtype, dtypes.Float64DType, dtypes.Float32DType, dtypes.Int64DType]
    )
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
        # Shown on screen by models_loader: a wrong remove_maxpool still loads but gives meaningless embeddings
        self.warning = None if meta else (f"no {meta_path.name} next to the weights - using config.yaml settings; "
                                          "copy it from Drive")
        self.input_size = int(meta.get("input_size", cfg_rec["input_size"]))
        self.model = EmbeddingNet(
            backbone=meta.get("backbone", cfg_rec["backbone"]),
            emb_dim=int(meta.get("emb_dim", cfg_rec["embedding_dim"])),
            pretrained=False,
            remove_maxpool=bool(meta.get("remove_maxpool", cfg_rec["remove_maxpool"])),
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
