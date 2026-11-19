import numpy as np

from smartattend.recognition.evaluate import mask_condition_scores


def test_mask_condition_scores_include_both_one_mask_orientations():
    clean = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    masked = np.array([[0.8, 0.2], [0.2, 0.8]], dtype=np.float32)
    idx_a = np.array([0])
    idx_b = np.array([1])

    scores = mask_condition_scores(clean, masked, idx_a, idx_b)

    assert set(scores) == {"no_mask", "one_masked", "both_masked"}
    assert scores["no_mask"].shape == (1,)
    assert scores["one_masked"].shape == (2,)
    assert scores["both_masked"].shape == (1,)
    assert np.allclose(scores["no_mask"], [0.0])
    assert np.allclose(scores["one_masked"][0], scores["one_masked"][1])
