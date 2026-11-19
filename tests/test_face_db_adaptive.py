import numpy as np
import pytest

from smartattend.recognition.face_db import FaceDatabase

RNG = np.random.default_rng(0)


def unit(v):
    return v / np.linalg.norm(v)


BASE = unit(RNG.normal(size=512))


def enrol_samples():
    return [unit(BASE + 0.02 * RNG.normal(size=512)) for _ in range(3)]


def similar(noise=0.3):
    return unit(BASE + noise * unit(RNG.normal(size=512)))


@pytest.fixture
def db():
    database = FaceDatabase(":memory:", threshold=0.3)
    database.enroll("E1", "Test", enrol_samples())
    yield database
    database.close()


def test_confident_real_login_updates_the_template(db):
    before = db._templates.copy()

    assert db.update_template("E1", similar(), is_real=True)

    assert not np.allclose(before, db._templates)
    assert np.linalg.norm(db._templates[0]) == pytest.approx(1.0, abs=1e-5)


def test_spoof_never_updates_the_template(db):
    before = db._templates.copy()

    assert not db.update_template("E1", similar(), is_real=False)

    assert np.array_equal(before, db._templates)


def test_score_below_threshold_plus_margin_does_not_update():
    strict = FaceDatabase(":memory:", threshold=0.95)
    strict.enroll("E1", "Test", enrol_samples())
    before = strict._templates.copy()

    assert not strict.update_template("E1", similar(), is_real=True)

    assert np.array_equal(before, strict._templates)
    strict.close()


def test_impostor_and_unknown_code_do_not_update(db):
    impostor = unit(RNG.normal(size=512))

    assert not db.update_template("E1", impostor, is_real=True)
    assert not db.update_template("NOPE", similar(), is_real=True)


def test_wrong_embedding_size_is_rejected(db):
    with pytest.raises(ValueError):
        db.update_template("E1", np.ones(10), is_real=True)


def test_update_is_saved_to_the_database_file(tmp_path):
    path = tmp_path / "faces.db"
    first = FaceDatabase(path, threshold=0.3)
    first.enroll("E1", "Test", enrol_samples())
    assert first.update_template("E1", similar(), is_real=True)
    saved = first._templates.copy()
    first.close()

    second = FaceDatabase(path, threshold=0.3)

    assert np.allclose(second._templates, saved)
    second.close()