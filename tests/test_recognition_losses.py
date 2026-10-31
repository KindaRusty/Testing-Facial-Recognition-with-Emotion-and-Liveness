"""Unit tests for face-recognition loss functions."""

import pytest
import torch

from smartattend.recognition.losses import BatchHardTripletLoss


def test_batch_hard_triplet_loss_collapsed_embeddings() -> None:
    loss_fn = BatchHardTripletLoss(margin=0.3)
    embeddings = torch.ones(4, 3, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1])

    loss, stats = loss_fn(embeddings, labels)

    assert torch.isclose(loss, torch.tensor(0.3), atol=1e-6)
    assert stats["d_ap"] == pytest.approx(stats["d_an"], abs=1e-6)
    assert stats["d_ap"] < 4e-4
    assert stats["violating"] == 1.0
    loss.backward()
    assert embeddings.grad is not None
    assert torch.isfinite(embeddings.grad).all()


def test_batch_hard_triplet_loss_requires_class_balanced_batch() -> None:
    loss_fn = BatchHardTripletLoss()

    with pytest.raises(ValueError, match="at least two identities"):
        loss_fn(torch.randn(3, 4), torch.tensor([0, 0, 1]))


def test_batch_hard_triplet_loss_requires_matching_batch_dimensions() -> None:
    loss_fn = BatchHardTripletLoss()

    with pytest.raises(ValueError, match="one label per embedding"):
        loss_fn(torch.randn(4, 4), torch.tensor([0, 0, 1]))
