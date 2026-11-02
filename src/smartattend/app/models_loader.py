"""Model loader with a real/dummy switch (issue #51, TV4 plan section 2).

load_models(cfg) returns the three models the pipeline needs:
- app.use_dummy_models: true  -> all dummies (weeks 1-2, or any laptop without weights);
- app.use_dummy_models: false -> the real model for every module whose weights file exists,
  and the dummy for any module whose weights are missing or fail to load, with a warning
  that the window shows on screen, so a demo never runs on a dummy by accident.

The Torch wrappers below follow each owner's training preprocessing exactly. They live
here until Hung (recognition/inference.py) and Bui Tien Hung (emotion/inference.py) ship
their own; then this file only imports them. Liveness has no real wrapper yet (no weights
from Hieu), so it always falls back to the dummy with a warning.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from smartattend.common.config import resolve
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness
from smartattend.common.interfaces import (
    EMOTION_LABELS,
    EmotionClassifier,
    EmotionResult,
    FaceEmbedder,
    LivenessChecker,
)

logger = logging.getLogger(__name__)

# Recognition training normalisation (recognition/dataset.py build_eval_transform)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Emotion training normalisation (emotion/dataset.py get_emotion_transforms)
EMOTION_MEAN = EMOTION_STD = 0.5
TORCH_THREADS = 4  # TV4 plan section 4.7
DUMMY_TAG = "dummy"  # model_tag of DummyEmbedder templates in the face gallery


def _torch_load(path: Path) -> Any:
    """torch.load restricted to tensors and plain data (no arbitrary code from the pickle).

    Checkpoints may hold numpy scalars (e.g. a val_f1 from sklearn), so those are allowed too.
    """
    import torch

    try:
        from numpy._core.multiarray import scalar  # numpy >= 2
    except ImportError:
        from numpy.core.multiarray import scalar  # numpy 1.x (the pinned version)
    allowed = [scalar, np.dtype]
    allowed += [getattr(getattr(np, "dtypes", None), name, None) for name in ("Float64DType", "Float32DType",
                                                                            "Int64DType")]
    with torch.serialization.safe_globals([g for g in allowed if g is not None]):
        return torch.load(path, map_location="cpu", weights_only=True)


class TorchFaceEmbedder(FaceEmbedder):
    """Hung's EmbeddingNet: 112x112 RGB crop -> resize to input_size -> ImageNet norm -> L2-normalised 512-d.

    Model settings (backbone, emb_dim, input_size, remove_maxpool) come from the .json that
    recognition/train.py writes next to the weights; without it, from config.yaml `recognition:`.
    """

    def __init__(self, weights: str | Path, cfg_rec: dict[str, Any]):
        import torch

        from smartattend.recognition.models import EmbeddingNet

        weights = Path(weights)
        state = _torch_load(weights)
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
        # Templates in the face gallery are only valid for these exact weights
        self.model_tag = f"{weights.name}:{_sha1(weights)[:12]}"

    def preprocess(self, face: np.ndarray) -> np.ndarray:
        """(112, 112, 3) uint8 RGB -> (3, S, S) float32, as in training (PIL bilinear resize)."""
        img = Image.fromarray(face).resize((self.input_size, self.input_size), Image.BILINEAR)
        x = (np.asarray(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    def embed(self, face: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            x = torch.from_numpy(self.preprocess(face)).unsqueeze(0)
            emb = torch.nn.functional.normalize(self.model(x), dim=1)[0]
        return emb.numpy().astype(np.float32)


class TorchEmotionClassifier(EmotionClassifier):
    """Bui Tien Hung's emotion model: RGB crop -> grey 48x48 -> (x - 0.5) / 0.5 -> 7-class softmax.

    The architecture comes from the checkpoint's "model_name" (falls back to
    emotion.backbone); weights from ckpt["model_state_dict"].
    """

    def __init__(self, weights: str | Path, cfg_emo: dict[str, Any]):
        import torch

        from smartattend.emotion.models import get_emotion_model

        ckpt = _torch_load(Path(weights))
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        labels = ckpt.get("labels") if isinstance(ckpt, dict) else None
        if labels is not None and tuple(labels) != EMOTION_LABELS:
            raise ValueError(f"checkpoint label order {labels} differs from EMOTION_LABELS {EMOTION_LABELS}")
        self.model_name = (ckpt.get("model_name") if isinstance(ckpt, dict) else None) or cfg_emo["backbone"]
        self.input_size = int(cfg_emo["input_size"])
        self.model = get_emotion_model(self.model_name, num_classes=len(EMOTION_LABELS), pretrained=False)
        self.model.load_state_dict(state)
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


@dataclass
class LoadedModels:
    embedder: FaceEmbedder
    liveness: LivenessChecker
    emotion: EmotionClassifier
    real: dict[str, bool] = field(default_factory=dict)  # module -> True if the real model is in use
    warnings: list[str] = field(default_factory=list)  # shown in the GUI
    recognition_tag: str = DUMMY_TAG  # which embedder made the vectors (FaceGallery model_tag)


def _load_or_dummy(
    module: str,
    weights: str,
    factory: Callable[[Path], Any] | None,
    dummy: Callable[[], Any],
    loaded: dict[str, Any],
    warnings: list[str],
) -> Any:
    path = resolve(weights)
    if not path.is_file():
        warnings.append(f"{module}: weights not found ({weights}) - using the DUMMY model")
    elif factory is None:
        warnings.append(f"{module}: {weights} found but there is no loader for it yet - using the DUMMY model")
    else:
        try:
            model = factory(path)
            loaded[module] = True
            logger.info("%s: loaded %s", module, weights)
            return model
        except Exception as exc:  # a broken file must not stop the demo: fall back, but loudly
            logger.exception("%s: could not load %s", module, weights)
            warnings.append(f"{module}: could not load {weights} ({type(exc).__name__}: {exc}) - using the DUMMY model")
    loaded[module] = False
    logger.warning(warnings[-1])
    return dummy()


def load_models(cfg: dict[str, Any]) -> LoadedModels:
    """Real models where weights exist (use_dummy_models: false), dummies otherwise."""
    if cfg["app"]["use_dummy_models"]:
        logger.info("app.use_dummy_models is true: using dummy liveness / recognition / emotion models")
        return LoadedModels(DummyEmbedder(), DummyLiveness(), DummyEmotion(),
                            real={"Recognition": False, "Liveness": False, "Emotion": False})

    warnings: list[str] = []
    real: dict[str, bool] = {}
    try:
        import torch

        torch.set_num_threads(TORCH_THREADS)
        rec_factory = lambda p: TorchFaceEmbedder(p, cfg["recognition"])  # noqa: E731
        emo_factory = lambda p: TorchEmotionClassifier(p, cfg["emotion"])  # noqa: E731
    except ImportError as exc:
        warnings.append(f"PyTorch is not installed ({exc}) - every model is a DUMMY")
        rec_factory = emo_factory = None

    embedder = _load_or_dummy("Recognition", cfg["recognition"]["weights"], rec_factory, DummyEmbedder, real,
                              warnings)
    liveness = _load_or_dummy("Liveness", cfg["liveness"]["weights"], None, DummyLiveness, real, warnings)
    emotion = _load_or_dummy("Emotion", cfg["emotion"]["weights"], emo_factory, DummyEmotion, real, warnings)
    return LoadedModels(embedder, liveness, emotion, real=real, warnings=warnings,
                        recognition_tag=getattr(embedder, "model_tag", DUMMY_TAG))


def _sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
