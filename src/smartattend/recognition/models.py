"""Embedding network shared by the Softmax, Triplet and ArcFace experiments (Member 1).

Only the embedder is deployed: inference.py loads EmbeddingNet and
L2-normalises its output to satisfy FaceEmbedder.embed() in common/interfaces.py.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from smartattend.common.interfaces import EMBEDDING_DIM
from smartattend.recognition.losses import ArcFaceHead


class EmbeddingNet(nn.Module):
    """timm backbone -> Linear -> BatchNorm1d. Output is NOT normalised.

    L2-normalise in the loss and at inference (see embed_normalized).

    remove_maxpool: the ResNet stem (stride-2 conv + maxpool) shrinks small images
    very fast. For 64x64 input, either upscale the images or set
    remove_maxpool=True. Compare both for one epoch, then keep the better one.
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        emb_dim: int = EMBEDDING_DIM,
        pretrained: bool = True,
        remove_maxpool: bool = False,
    ):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        if remove_maxpool:
            if not hasattr(self.backbone, "maxpool"):
                raise ValueError(f"{backbone} has no maxpool layer to remove")
            self.backbone.maxpool = nn.Identity()
        self.emb_dim = emb_dim
        self.head = nn.Sequential(
            nn.Linear(self.backbone.num_features, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def embed_normalized(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward(x), dim=1)


class SoftmaxClassifier(nn.Module):
    """Embedder + linear classifier over the training identities (Softmax baseline).

    forward returns (logits, embedding). Save only `model.embedder.state_dict()`
    as the deployable weights; the classifier layer is thrown away after training.
    """

    def __init__(self, embedder: EmbeddingNet, num_classes: int):
        super().__init__()
        self.embedder = embedder
        self.fc = nn.Linear(embedder.emb_dim, num_classes)

    def forward(self, x: torch.Tensor):
        emb = self.embedder(x)
        return self.fc(emb), emb


class ArcFaceClassifier(nn.Module):
    """Embedder + ArcFaceHead over the training identities.

    forward(x, labels) returns (margin_logits, plain_logits, embedding). Save only
    `model.embedder.state_dict()` as the deployable weights, like SoftmaxClassifier.
    """

    def __init__(self, embedder: EmbeddingNet, num_classes: int, s: float = 30.0, m: float = 0.5):
        super().__init__()
        self.embedder = embedder
        self.head = ArcFaceHead(embedder.emb_dim, num_classes, s=s, m=m)

    def forward(self, x: torch.Tensor, labels: torch.Tensor):
        emb = self.embedder(x)
        margin_logits, plain_logits = self.head(emb, labels)
        return margin_logits, plain_logits, emb


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)