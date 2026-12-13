"""Similarity helpers shared by recognition training/evaluation and the app.

Keeping one implementation guarantees the threshold chosen from the ROC curve
means the same thing at evaluation time and at runtime.
"""
from __future__ import annotations

import numpy as np
# Calculations of L2
def l2_normalize(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)

# Calculate cosine similarity
def cosine_similarity(a: np.ndarray, b: np.ndarray, normalized: bool = False) -> np.ndarray:
    # Higher means more similar. Works on single vectors or row-wise batches.
    if not normalized:
        a, b = l2_normalize(a), l2_normalize(b)
    return np.sum(a * b, axis=-1)

#Calculate euclid distance
def euclidean_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Lower means more similar.
    return np.linalg.norm(a - b, axis=-1)

# Scoring
def similarity_score(a: np.ndarray, b: np.ndarray, metric: str) -> np.ndarray:
    # High score means the higher chance of being the same person
    if metric == "cosine":
        return cosine_similarity(a, b)
    if metric == "euclidean":
        return -euclidean_distance(a, b)
    raise ValueError(f"Unknown metric: {metric!r}")
