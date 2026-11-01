"""IoU face tracker (issue #48): ids stay stable while a face moves a little, new faces get new ids."""

import pytest

from smartattend.app.tracker import IoUTracker, iou


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_slightly_moving_face_keeps_its_id():
    tracker = IoUTracker(iou_threshold=0.3)
    [first] = tracker.update([(100, 100, 120, 120)])
    ids = [tracker.update([(100 + 4 * i, 100 + 2 * i, 120, 120)])[0] for i in range(1, 20)]
    assert set(ids) == {first}


def test_ids_follow_faces_not_detection_order():
    tracker = IoUTracker()
    left, right = (50, 100, 100, 100), (400, 100, 100, 100)
    a, b = tracker.update([left, right])
    assert a != b
    # The detector now lists the right face first (e.g. it became more confident)
    assert tracker.update([(402, 101, 100, 100), (48, 99, 100, 100)]) == [b, a]


def test_new_face_far_away_gets_a_new_id():
    tracker = IoUTracker()
    [a] = tracker.update([(50, 100, 100, 100)])
    ids = tracker.update([(52, 100, 100, 100), (400, 100, 100, 100)])
    assert ids[0] == a and ids[1] != a


def test_short_dropout_keeps_id_long_absence_drops_it():
    tracker = IoUTracker(max_missed=2)
    box = (100, 100, 120, 120)
    [a] = tracker.update([box])
    tracker.update([])
    tracker.update([])  # missed 2 frames: still alive
    assert tracker.update([box]) == [a]
    for _ in range(3):
        tracker.update([])
    assert tracker.removed == [a]
    [b] = tracker.update([box])
    assert b != a  # ids are never reused
