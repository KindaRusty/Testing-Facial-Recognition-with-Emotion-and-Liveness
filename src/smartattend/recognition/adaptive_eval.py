"""Evaluate the adaptive template (issue #16, scenario B).

Mean match score of probe embeddings (hat, glasses, lighting) before vs after up to
20 adaptive updates, using only the FaceDatabase API. Embeddings are plain arrays
(N, 512) produced by TorchFaceEmbedder, so this script needs no model or camera.
"""

from __future__ import annotations

import numpy as np

from smartattend.recognition.face_db import FaceDatabase


def evaluate_adaptive(
    enroll: list[np.ndarray],
    updates: list[np.ndarray],
    probes: list[np.ndarray],
    threshold: float,
    metric: str = "cosine",
    n_updates: int = 20,
) -> dict:
    """enroll: enrolment samples; updates: login embeddings offered one by one (all REAL);
    probes: held-out embeddings of the same person under appearance changes."""
    db = FaceDatabase(":memory:", metric=metric, threshold=threshold)
    db.enroll("E1", "eval", enroll)

    before = float(np.mean([db.identify(p)[1] for p in probes]))
    applied = sum(db.update_template("E1", u, is_real=True) for u in updates[:n_updates])
    after = float(np.mean([db.identify(p)[1] for p in probes]))
    db.close()
    return {
        "mean_before": before,
        "mean_after": after,
        "gain": after - before,
        "updates_applied": applied,
        "updates_offered": min(n_updates, len(updates)),
    }


def spoof_test(enroll: list[np.ndarray], spoofs: list[np.ndarray], threshold: float) -> bool:
    """A non-REAL sample must never change the template."""
    db = FaceDatabase(":memory:", threshold=threshold)
    db.enroll("E1", "eval", enroll)
    before = db._templates.copy()
    updated = any(db.update_template("E1", s, is_real=False) for s in spoofs)
    unchanged = np.array_equal(before, db._templates)
    db.close()
    return (not updated) and unchanged