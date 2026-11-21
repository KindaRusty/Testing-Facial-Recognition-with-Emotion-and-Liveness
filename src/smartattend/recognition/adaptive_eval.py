"""Evaluate the adaptive template (issue #16, scenario B) on the app's own InMemoryGallery.

Mean match score of probe embeddings (hat, glasses, lighting) before vs after up to 20 adaptive
updates. Embeddings are plain arrays (N, 512) from TorchFaceEmbedder, so no model or camera is needed.
SPOOF faces never reach gallery.adapt(): the pipeline stops them at the liveness step.
"""

from __future__ import annotations

import numpy as np

from smartattend.app.gallery import InMemoryGallery


def evaluate_adaptive(
    enroll: list[np.ndarray],
    updates: list[np.ndarray],
    probes: list[np.ndarray],
    threshold: float,
    metric: str = "cosine",
    top_k: int = 2,
    min_margin: float = 0.05,
    n_updates: int = 20,
) -> dict:
    """enroll: registration samples; updates: login embeddings offered one by one (all REAL);
    probes: held-out embeddings of the same person under appearance changes.
    Use the recognition settings from config.yaml for threshold / metric / top_k / min_margin."""
    gallery = InMemoryGallery(metric, threshold, top_k, min_margin)
    gallery.enroll("E1", "eval", enroll)

    before = float(np.mean([gallery.score_of("E1", p) for p in probes]))
    applied = sum(gallery.adapt("E1", u) for u in updates[:n_updates])
    after = float(np.mean([gallery.score_of("E1", p) for p in probes]))
    return {
        "mean_before": before,
        "mean_after": after,
        "gain": after - before,
        "updates_applied": applied,
        "updates_offered": min(n_updates, len(updates)),
    }