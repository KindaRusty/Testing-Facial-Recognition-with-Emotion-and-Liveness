"""Model loader with a real/dummy switch (issue #51, TV4 plan section 2).

- app.use_dummy_models: true  -> all dummies (any laptop without weights);
- app.use_dummy_models: false -> the real model for every module whose weights load, and the
  dummy plus an on-screen warning otherwise, so a demo never runs on a dummy by accident.

Each real model is the module owner's own inference class, used as soon as their
inference.py is in this checkout, so merging their PR is enough (no change here):

| Module      | Owner's class (call made by the loader)                                    |
|-------------|----------------------------------------------------------------------------|
| Recognition | recognition/inference.py  TorchFaceEmbedder(weights_path, cfg=cfg, device="cpu")    |
| Liveness    | liveness/inference.py     TorchLivenessChecker(weights_path, cfg=cfg, device="cpu") |
| Emotion     | emotion/inference.py      TorchEmotionClassifier(weights_path, cfg["emotion"])      |

`cfg` is the whole config.yaml dict. Until recognition/inference.py lands, recognition uses
the app's own wrapper (torch_models.py). Liveness has no fallback wrapper: without Hieu's
inference.py it stays on the dummy, with a warning.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from smartattend.common.config import resolve
from smartattend.common.dummy import DummyEmbedder, DummyEmotion, DummyLiveness
from smartattend.common.interfaces import EmotionClassifier, FaceEmbedder, LivenessChecker

logger = logging.getLogger(__name__)

TORCH_THREADS = 4  # TV4 plan section 4.7
RECOGNITION_MODULE = "smartattend.recognition.inference"
LIVENESS_MODULE = "smartattend.liveness.inference"


@dataclass
class LoadedModels:
    embedder: FaceEmbedder
    liveness: LivenessChecker
    emotion: EmotionClassifier
    warnings: list[str] = field(default_factory=list)  # shown in the GUI


def owner_class(module: str, name: str) -> Callable[[], Callable[..., Any]] | None:
    """A getter for `module.name`, or None while that module is not in this checkout.

    The module is imported only when the getter is called (inside the loader's try/except),
    so an import error in a teammate's file falls back to the dummy with the error on screen.
    """
    try:
        if importlib.util.find_spec(module) is None:
            return None
    except ModuleNotFoundError:  # the parent package itself is missing
        return None
    return lambda: getattr(importlib.import_module(module), name)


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
            logger.info("%s: loaded %s with %s", module, weights, type(model).__name__)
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
    rec_factory = live_factory = emo_factory = None
    try:
        import torch

        from smartattend.emotion.inference import TorchEmotionClassifier

        torch.set_num_threads(TORCH_THREADS)
        emo_factory = lambda p: TorchEmotionClassifier(p, cfg["emotion"])  # noqa: E731
        rec_class = owner_class(RECOGNITION_MODULE, "TorchFaceEmbedder")
        if rec_class is not None:
            rec_factory = lambda p: rec_class()(p, cfg=cfg, device="cpu")  # noqa: E731
        else:
            from .torch_models import TorchFaceEmbedder

            rec_factory = lambda p: TorchFaceEmbedder(p, cfg["recognition"])  # noqa: E731
        live_class = owner_class(LIVENESS_MODULE, "TorchLivenessChecker")
        if live_class is not None:
            live_factory = lambda p: live_class()(p, cfg=cfg, device="cpu")  # noqa: E731
    except ImportError as exc:
        warnings.append(f"PyTorch is not installed ({exc}) - every model is a DUMMY")

    return LoadedModels(
        embedder=_load_or_dummy("Recognition", cfg["recognition"]["weights"], rec_factory, DummyEmbedder, warnings),
        liveness=_load_or_dummy("Liveness", cfg["liveness"]["weights"], live_factory, DummyLiveness, warnings),
        emotion=_load_or_dummy("Emotion", cfg["emotion"]["weights"], emo_factory, DummyEmotion, warnings),
        warnings=warnings,
    )
