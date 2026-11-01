"""Unit tests for face-recognition batch sampling."""

from collections import Counter

import pytest

from smartattend.recognition.dataset import PKSampler


def test_pk_sampler_yields_p_identities_and_k_examples_per_identity() -> None:
    targets = [0, 0, 1, 1, 1, 2, 2, 3]
    sampler = PKSampler(targets, p=3, k=2, batches_per_epoch=5, seed=7)

    batches = list(sampler)

    assert len(batches) == 5
    for batch in batches:
        counts = Counter(targets[index] for index in batch)
        assert len(counts) == 3
        assert set(counts.values()) == {2}


def test_pk_sampler_samples_with_replacement_for_small_classes() -> None:
    targets = [0, 1, 1]
    sampler = PKSampler(targets, p=2, k=2, batches_per_epoch=1)

    batch = next(iter(sampler))

    assert len(batch) == 4
    assert Counter(targets[index] for index in batch) == {0: 2, 1: 2}


@pytest.mark.parametrize(
    ("targets", "kwargs", "message"),
    [
        ([0, 0, 1, 1], {"p": 1}, "p must be at least 2"),
        ([0, 0, 1, 1], {"k": 1}, "k must be at least 2"),
        ([0, 0, 1, 1], {"batches_per_epoch": -1}, "batches_per_epoch"),
        ([0, 0], {}, "at least two identities"),
        ([], {}, "at least two identities"),
    ],
)
def test_pk_sampler_rejects_invalid_inputs(targets, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        PKSampler(targets, **kwargs)
