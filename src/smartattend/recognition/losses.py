"""Loss functions for face recognition training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchHardTripletLoss(nn.Module):
    """Batch-hard triplet loss on L2-normalised embeddings.

    For each anchor, the farthest same-identity example is paired with the
    closest different-identity example. Every batch must contain at least two
    examples per identity and at least two identities.
    """

    def __init__(self, margin: float = 0.3):
        super().__init__()
        if margin < 0:
            raise ValueError(f"margin must be non-negative, got {margin}")
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must have shape (batch, features), got {tuple(embeddings.shape)}")
        if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
            raise ValueError("labels must be one-dimensional with one label per embedding")
        if labels.device != embeddings.device:
            raise ValueError("embeddings and labels must be on the same device")

        _, counts = torch.unique(labels, return_counts=True)
        if counts.numel() < 2 or torch.any(counts < 2):
            raise ValueError("each batch must contain at least two identities with at least two examples each")

        emb = F.normalize(embeddings.float(), dim=1)
        dist = torch.sqrt((2.0 - 2.0 * emb @ emb.t()).clamp(min=1e-12))

        same = labels.unsqueeze(0) == labels.unsqueeze(1)
        eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
        positive = same & ~eye
        negative = ~same

        d_ap = (dist * positive).max(dim=1).values
        d_an = (dist + (~negative) * 1e6).min(dim=1).values
        per_anchor = F.relu(d_ap - d_an + self.margin)
        stats = {
            "d_ap": d_ap.mean().item(),
            "d_an": d_an.mean().item(),
            "violating": (per_anchor > 0).float().mean().item(),
        }
        return per_anchor.mean(), stats
