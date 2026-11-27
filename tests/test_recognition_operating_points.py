import csv

import numpy as np

from smartattend.recognition.evaluate import make_operating_point_rows, save_operating_points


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
