"""Runtime face embedder (Member 1, issue #21).

TorchFaceEmbedder implements the FaceEmbedder contract from common/interfaces.py:
it takes the aligned 112x112 RGB uint8 crop from the detector and returns an
L2-normalised float32 vector of shape (EMBEDDING_DIM,).

Preprocessing is the SAME function used for validation in training
(dataset.build_eval_transform), so the runtime input matches what the model saw.

Weights come from configs/config.yaml (recognition.weights). A `.json` file with
the same stem must sit next to the `.pth` (train.py writes it, and the two files
are renamed together). It stores the settings needed to rebuild the model,
notably `remove_maxpool`, which has no parameters: loading the weights into a
model built with the wrong value would succeed silently and give wrong
embeddings, so a missing sidecar is an error here, not a guess.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from smartattend.common.config import load_config, resolve
from smartattend.common.interfaces import EMBEDDING_DIM, FaceEmbedder
from smartattend.recognition.dataset import build_eval_transform
from smartattend.recognition.models import EmbeddingNet

log = logging.getLogger("recognition.inference")


class TorchFaceEmbedder(FaceEmbedder):
    """ResNet embedder loaded from a checkpoint trained by recognition/train.py.

    Args:
        weights_path: embedder state_dict (.pth). Default: recognition.weights in config.yaml.
        cfg: config dict. Default: configs/config.yaml.
        device: "cpu" / "cuda". Default: cuda when available.
        flip_tta: average the embedding of the image and its horizontal mirror.
        remove_maxpool: only needed if there is no .json next to the weights.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        cfg: dict | None = None,
        device: str | None = None,
        flip_tta: bool = False,
        remove_maxpool: bool | None = None,
    ):
        cfg = cfg or load_config()
        rec = cfg["recognition"]
        weights = Path(weights_path if weights_path is not None else rec["weights"])
        if not weights.is_absolute():
            weights = Path(resolve(weights))  # config paths are relative to the repository root
        if not weights.is_file():
            raise FileNotFoundError(f"Recognition weights not found: {weights}")

        meta_path = weights.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        if remove_maxpool is None:
            if "remove_maxpool" not in meta:
                raise FileNotFoundError(
                    f"{meta_path} is missing. Keep the .json next to the .pth (rename both together), "
                    "or pass remove_maxpool explicitly."
                )
            remove_maxpool = bool(meta["remove_maxpool"])

        backbone = meta.get("backbone", rec["backbone"])
        emb_dim = int(meta.get("emb_dim", rec["embedding_dim"]))
        if emb_dim != EMBEDDING_DIM:
            raise ValueError(f"Model embedding size is {emb_dim}, the contract requires {EMBEDDING_DIM}")
        # The size the model was trained at wins; warn if the config disagrees.
        self.input_size = int(meta.get("input_size", rec["input_size"]))
        if self.input_size != int(rec["input_size"]):
            log.warning(
                "recognition.input_size is %s in config.yaml but the weights were trained at %s; using %s",
                rec["input_size"], self.input_size, self.input_size,
            )

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.flip_tta = flip_tta
        self.model = EmbeddingNet(
            backbone=backbone, emb_dim=emb_dim, pretrained=False, remove_maxpool=remove_maxpool
        )
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()
        self._transform = build_eval_transform(self.input_size)

    # ------------------------------------------------------------------ #
    def _prepare(self, face: np.ndarray) -> torch.Tensor:
        if not isinstance(face, np.ndarray) or face.dtype != np.uint8:
            raise ValueError("face must be a uint8 numpy array (RGB)")
        if face.ndim != 3 or face.shape[2] != 3:
            raise ValueError(f"face must have shape (H, W, 3), got {face.shape}")
        image = Image.fromarray(np.ascontiguousarray(face))
        return self._transform(image).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def embed(self, face: np.ndarray) -> np.ndarray:
        """Return a (EMBEDDING_DIM,) float32 L2-normalised vector for one RGB face crop."""
        x = self._prepare(face)
        emb = F.normalize(self.model(x), dim=1)
        if self.flip_tta:
            mirrored = F.normalize(self.model(torch.flip(x, dims=[3])), dim=1)
            emb = F.normalize(emb + mirrored, dim=1)
        return emb[0].cpu().numpy().astype(np.float32)