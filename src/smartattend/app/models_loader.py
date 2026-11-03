"""Model loader with a real/dummy switch (issue #51, TV4 plan section 2).

- app.use_dummy_models: true  -> all dummies (any laptop without weights);
- app.use_dummy_models: false -> the real model for every module whose weights load, and the
  dummy plus an on-screen warning otherwise, so a demo never runs on a dummy by accident.
Liveness has no real wrapper yet (no weights from Hieu), so it always falls back to the dummy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from smartattend.common.config import resolve
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness
from smartattend.common.interfaces import EmotionClassifier, FaceEmbedder, LivenessChecker

logger = logging.getLogger(__name__)

TORCH_THREADS = 4  # TV4 plan section 4.7


@dataclass
class LoadedModels:
    embedder: FaceEmbedder
    liveness: LivenessChecker
    emotion: EmotionClassifier
    warnings: list[str] = field(default_factory=list)  # shown in the GUI


def _load_or_dummy(module: str, weights: str, factory: Callable[[Path], Any] | None,
                   dummy: Callable[[], Any], warnings: list[str]) -> Any:
    path = resolve(weights)
    if not path.is_file():
        warnings.append(f"{module}: weights not found ({weights}) - using the DUMMY model")
    elif factory is None:
        warnings.append(f"{module}: {weights} found but there is no loader for it yet - using the DUMMY model")
    else:
        try:
            model = factory(path)
            logger.info("%s: loaded %s", module, weights)
            if getattr(model, "warning", None):
                warnings.append(f"{module}: {model.warning}")
                logger.warning(warnings[-1])
            return model
        except Exception as exc:  # a broken file must not stop the demo: fall back, but loudly
            logger.exception("%s: could not load %s", module, weights)
            warnings.append(f"{module}: could not load {weights} ({type(exc).__name__}: {exc}) - using the DUMMY model")
    logger.warning(warnings[-1])
    return dummy()


def load_models(cfg: dict[str, Any]) -> LoadedModels:
    """Real models where weights exist (use_dummy_models: false), dummies otherwise."""
    if cfg["app"]["use_dummy_models"]:
        logger.info("app.use_dummy_models is true: using dummy liveness / recognition / emotion models")
        return LoadedModels(DummyEmbedder(), DummyLiveness(), DummyEmotion())

    warnings: list[str] = []
    try:
        import torch

        from smartattend.emotion.inference import TorchEmotionClassifier

        from .torch_models import TorchFaceEmbedder

        torch.set_num_threads(TORCH_THREADS)
        rec_factory = lambda p: TorchFaceEmbedder(p, cfg["recognition"])  # noqa: E731
        emo_factory = lambda p: TorchEmotionClassifier(p, cfg["emotion"])  # noqa: E731
    except ImportError as exc:
        warnings.append(f"PyTorch is not installed ({exc}) - every model is a DUMMY")
        rec_factory = emo_factory = None

    return LoadedModels(
        embedder=_load_or_dummy("Recognition", cfg["recognition"]["weights"], rec_factory, DummyEmbedder, warnings),
        liveness=_load_or_dummy("Liveness", cfg["liveness"]["weights"], None, DummyLiveness, warnings),
        emotion=_load_or_dummy("Emotion", cfg["emotion"]["weights"], emo_factory, DummyEmotion, warnings),
        warnings=warnings,
    )
