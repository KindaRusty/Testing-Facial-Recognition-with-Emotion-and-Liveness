"""Loss functions for face recognition training."""

from __future__ import annotations

import math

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


class ArcFaceHead(nn.Module):
    """ArcFace (additive angular margin) classification head.

    Both the embedding and every class weight vector are L2-normalised, so each logit
    is cos(theta). The margin m is added to the angle of the TRUE class only,
    cos(theta + m), then everything is multiplied by the scale s.

    The margin can be changed during training with set_margin(): train.py ramps it
    from 0 to its target so a head with random weights does not wreck a pretrained
    embedder. With m = 0 this is a plain cosine-softmax head.

    forward(embeddings, labels) -> (margin_logits, plain_logits)
        margin_logits: use with cross-entropy for the loss
        plain_logits : s * cos(theta) without the margin, use for train accuracy
    The head is discarded after training; only the embedder is deployed.
    """

    def __init__(self, emb_dim: int, num_classes: int, s: float = 30.0, m: float = 0.5):
        super().__init__()
        if s <= 0:
            raise ValueError(f"scale s must be positive, got {s}")
        self.s = s
        self.weight = nn.Parameter(torch.empty(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.set_margin(m)

    def set_margin(self, m: float) -> None:
        if not 0.0 <= m < math.pi / 2:
            raise ValueError(f"margin must be in [0, pi/2), got {m}")
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        # When theta + m would pass pi, cos(theta + m) stops being monotonic;
        # use the linear fallback cos(theta) - sin(pi - m) * m instead.
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must have shape (batch, features), got {tuple(embeddings.shape)}")
        if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
            raise ValueError("labels must be one-dimensional with one label per embedding")
        # Always compute in float32: sqrt near +-1 is unstable under fp16 autocast.
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            emb = F.normalize(embeddings.float(), dim=1)
            w = F.normalize(self.weight.float(), dim=1)
            cos = (emb @ w.t()).clamp(-1.0, 1.0)
            sin = (1.0 - cos * cos).clamp(min=1e-7).sqrt()
            phi = cos * self.cos_m - sin * self.sin_m  # cos(theta + m)
            phi = torch.where(cos > self.th, phi, cos - self.mm)
            onehot = F.one_hot(labels, cos.size(1)).bool()
            margin_logits = torch.where(onehot, phi, cos) * self.s
            plain_logits = cos * self.s
        return margin_logits, plain_logits