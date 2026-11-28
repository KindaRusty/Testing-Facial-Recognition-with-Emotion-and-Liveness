import csv

import numpy as np

from smartattend.recognition.evaluate import make_operating_point_rows, save_operating_points, verification_metrics


def test_operating_points_count_scores_equal_to_threshold_as_accepted():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.8, 0.4, 0.5, 0.2])

    rows = make_operating_point_rows("triplet_v4_mask", "pairs.txt", labels, scores, [0.5, 0.6])

    assert rows == [
        {
            "model": "triplet_v4_mask",
            "pairs_file": "pairs.txt",
            "n_pairs": 4,
            "metric": "cosine",
            "threshold": 0.5,
            "tpr": 0.5,
            "fpr": 0.5,
        },
        {
            "model": "triplet_v4_mask",
            "pairs_file": "pairs.txt",
            "n_pairs": 4,
            "metric": "cosine",
            "threshold": 0.6,
            "tpr": 0.5,
            "fpr": 0.0,
        },
    ]


def test_save_operating_points_writes_csv_header_and_rows(tmp_path):
    rows = make_operating_point_rows(
        "triplet_v4_mask",
        "pairs.txt",
        np.array([1, 0]),
        np.array([0.7, 0.3]),
        [0.5],
    )
    output = tmp_path / "tables" / "recognition_operating_points.csv"

    save_operating_points(output, rows)

    with output.open(newline="", encoding="utf-8") as f:
        saved = list(csv.DictReader(f))
    assert saved == [
        {
            "model": "triplet_v4_mask",
            "pairs_file": "pairs.txt",
            "n_pairs": "2",
            "metric": "cosine",
            "threshold": "0.5",
            "tpr": "1.0",
            "fpr": "0.0",
        }
    ]


def test_rates_agree_with_the_roc_operating_point():
    rng = np.random.default_rng(0)
    labels = np.repeat([1, 0], 2000)
    scores = np.r_[rng.normal(0.6, 0.15, 2000), rng.normal(0.1, 0.15, 2000)]
    stats, (fpr, tpr) = verification_metrics(labels, scores)
    row, = make_operating_point_rows("triplet_v4_mask", "pairs.txt", labels, scores, [stats["thr_fpr1"]])

    roc_index = int(np.searchsorted(fpr, 0.01))
    np.testing.assert_allclose([row["fpr"], row["tpr"]], [fpr[roc_index], tpr[roc_index]])


def test_a_stricter_threshold_never_accepts_more_pairs():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.6, 0.4, 0.45, 0.1])
    low, high = make_operating_point_rows("triplet_v4_mask", "pairs.txt", labels, scores, [0.335, 0.50])

    assert high["tpr"] <= low["tpr"]
    assert high["fpr"] <= low["fpr"]
