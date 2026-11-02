"""FaceGallery: registrations survive a restart, other-model templates are ignored, margin rule."""

import numpy as np
import pytest

from smartattend.app.face_gallery import FaceGallery
from smartattend.common.metrics import l2_normalize


def unit(*values):
    v = np.zeros(8, dtype=np.float32)
    v[: len(values)] = values
    return l2_normalize(v).astype(np.float32)


KIEN, HUNG = unit(1, 0, 0), unit(0, 1, 0)
BETWEEN = unit(1, 1, 0)  # equally close to both


@pytest.fixture
def db(tmp_path):
    return tmp_path / "smartattend.db"


def test_registration_survives_a_restart(db):
    gallery = FaceGallery(db, threshold=0.5, model_tag="softmax_best.pth:abc")
    gallery.enroll("EMP001", "Kien", [KIEN, unit(1, 0.1, 0)])
    gallery.close()

    reopened = FaceGallery(db, threshold=0.5, model_tag="softmax_best.pth:abc")
    assert "EMP001" in reopened and reopened.name_of("EMP001") == "Kien"
    assert reopened.identify(KIEN)[:2] == ("EMP001", "Kien")
    assert reopened.warnings == []
    [row] = reopened.list_registrations()
    assert (row.employee_id, row.n_samples, row.model_tags) == ("EMP001", 2, ("softmax_best.pth:abc",))


def test_templates_of_another_model_are_ignored_with_a_warning(db):
    FaceGallery(db, model_tag="dummy").enroll("EMP001", "Kien", [KIEN])

    real = FaceGallery(db, threshold=0.5, model_tag="softmax_best.pth:abc")
    assert len(real) == 0 and "EMP001" not in real
    assert real.identify(KIEN) == (None, None, None)
    [warning] = real.warnings
    assert "EMP001" in warning and "register them again" in warning


def test_re_registering_after_a_model_change_replaces_the_old_samples(db):
    FaceGallery(db, model_tag="dummy").enroll("EMP001", "Kien", [HUNG, HUNG])

    real = FaceGallery(db, threshold=0.5, model_tag="softmax_best.pth:abc")
    real.enroll("EMP001", "Nguyen Thanh Kien", [KIEN])
    assert real.warnings == []
    assert real.identify(KIEN)[:2] == ("EMP001", "Nguyen Thanh Kien")
    [row] = real.list_registrations()
    assert row.model_tags == ("softmax_best.pth:abc",) and row.n_samples == 1
    with pytest.raises(ValueError, match="already registered"):
        real.enroll("EMP001", "Someone else", [HUNG])


def test_stranger_is_unknown_but_the_closest_person_is_reported():
    gallery = FaceGallery(threshold=0.9)
    gallery.enroll("EMP001", "Kien", [KIEN])
    m = gallery.match(unit(1, 1, 0))  # cosine 0.71 < 0.9
    assert m.employee_id is None and m.name is None
    assert (m.closest_id, m.closest_name) == ("EMP001", "Kien")
    assert m.score == pytest.approx(0.7071, abs=1e-3)


def test_margin_rejects_a_face_between_two_people():
    gallery = FaceGallery(threshold=0.5, min_margin=0.05)
    gallery.enroll("EMP001", "Kien", [KIEN])
    gallery.enroll("EMP002", "Hung", [HUNG])
    m = gallery.match(BETWEEN)  # 0.71 to both: above the threshold, but a coin flip
    assert m.employee_id is None and m.margin == pytest.approx(0.0, abs=1e-6)
    assert gallery.identify(KIEN)[0] == "EMP001"  # a clear match still passes
    assert gallery.match(KIEN).margin == pytest.approx(1.0)


def test_find_duplicate_ignores_the_margin():
    gallery = FaceGallery(threshold=0.5, min_margin=0.05)
    gallery.enroll("EMP001", "Kien", [KIEN])
    gallery.enroll("EMP002", "Hung", [HUNG])
    assert gallery.find_duplicate([BETWEEN]) in {"EMP001", "EMP002"}  # "possibly already registered"
    assert gallery.find_duplicate([unit(0, 0, 1)]) is None


def test_scores_cover_every_person():
    gallery = FaceGallery()
    assert gallery.scores(KIEN) == {}
    gallery.enroll("EMP001", "Kien", [KIEN])
    gallery.enroll("EMP002", "Hung", [HUNG])
    scores = gallery.scores(KIEN)
    assert scores["EMP001"] == pytest.approx(1.0) and scores["EMP002"] == pytest.approx(0.0)


def test_euclidean_threshold_is_a_distance():
    gallery = FaceGallery(metric="euclidean", threshold=0.5)
    gallery.enroll("EMP001", "Kien", [KIEN])
    assert gallery.identify(KIEN)[0] == "EMP001"  # distance 0 <= 0.5
    assert gallery.identify(-KIEN)[0] is None  # distance 2 > 0.5


def test_delete_and_delete_stale(db):
    FaceGallery(db, model_tag="dummy").enroll("EMP009", "Old", [HUNG])
    gallery = FaceGallery(db, model_tag="real")
    gallery.enroll("EMP001", "Kien", [KIEN])
    gallery.enroll("EMP002", "Hung", [HUNG])

    assert gallery.delete_stale() == ["EMP009"]
    assert gallery.delete("EMP002") and not gallery.delete("EMP404")
    assert [r.employee_id for r in gallery.list_registrations()] == ["EMP001"]
    assert "EMP002" not in gallery and gallery.identify(HUNG)[0] != "EMP002"
    gallery.close()
    assert [r.employee_id for r in FaceGallery(db, model_tag="real").list_registrations()] == ["EMP001"]
