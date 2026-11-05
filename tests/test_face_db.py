"""Unit tests for FaceDatabase (random unit vectors stand in for real embeddings)."""

import sqlite3

import numpy as np
import pytest

from smartattend.common.interfaces import EMBEDDING_DIM
from smartattend.recognition.face_db import FaceDatabase


def _person(rng):
    v = rng.normal(size=EMBEDDING_DIM)
    return v / np.linalg.norm(v)


def _shots(center, rng, n=5, noise=0.05):
    out = []
    for _ in range(n):
        v = center + noise * rng.normal(size=EMBEDDING_DIM) / np.sqrt(EMBEDDING_DIM) * 5
        out.append((v / np.linalg.norm(v)).astype(np.float32))
    return out


@pytest.fixture
def db(tmp_path):
    database = FaceDatabase(tmp_path / "test.db", metric="cosine", threshold=0.5)
    yield database
    database.close()


def test_enroll_then_identify_same_person(db):
    rng = np.random.default_rng(0)
    alice, bob = _person(rng), _person(rng)
    db.enroll("A001", "Alice", _shots(alice, rng))
    db.enroll("B002", "Bob", _shots(bob, rng))
    assert db.identify(_shots(alice, rng, n=1)[0])[0] == "A001"
    assert db.identify(_shots(bob, rng, n=1)[0])[0] == "B002"


def test_unknown_person_is_rejected(db):
    rng = np.random.default_rng(1)
    db.enroll("A001", "Alice", _shots(_person(rng), rng))
    code, score = db.identify(_person(rng))
    assert code is None and score < 0.5


def test_empty_database(db):
    code, score = db.identify(_person(np.random.default_rng(2)))
    assert code is None and score == float("-inf")


def test_duplicate_code_raises(db):
    rng = np.random.default_rng(3)
    p = _person(rng)
    db.enroll("A001", "Alice", _shots(p, rng))
    with pytest.raises(ValueError):
        db.enroll("A001", "Alice again", _shots(p, rng))


def test_find_duplicate(db):
    rng = np.random.default_rng(4)
    alice, bob = _person(rng), _person(rng)
    db.enroll("A001", "Alice", _shots(alice, rng))
    assert db.find_duplicate(_shots(alice, rng)) == "A001"
    assert db.find_duplicate(_shots(bob, rng)) is None


def test_persists_across_reopen(tmp_path):
    rng = np.random.default_rng(5)
    alice = _person(rng)
    first = FaceDatabase(tmp_path / "p.db", threshold=0.5)
    first.enroll("A001", "Alice", _shots(alice, rng))
    first.close()
    second = FaceDatabase(tmp_path / "p.db", threshold=0.5)
    assert second.identify(_shots(alice, rng, n=1)[0])[0] == "A001"
    second.close()


def test_delete(db):
    rng = np.random.default_rng(6)
    alice = _person(rng)
    db.enroll("A001", "Alice", _shots(alice, rng))
    assert db.delete("A001") is True
    assert db.identify(_shots(alice, rng, n=1)[0])[0] is None
    assert db.list_employees() == []


def test_euclidean_threshold_is_a_distance(tmp_path):
    rng = np.random.default_rng(7)
    alice, bob = _person(rng), _person(rng)
    database = FaceDatabase(tmp_path / "e.db", metric="euclidean", threshold=1.0)
    database.enroll("A001", "Alice", _shots(alice, rng))
    code, score = database.identify(_shots(alice, rng, n=1)[0])
    assert code == "A001" and score <= 0  # score is a negative distance
    assert database.identify(bob)[0] is None
    database.close()


def test_only_embeddings_are_stored(db, tmp_path):
    rng = np.random.default_rng(8)
    db.enroll("A001", "Alice", _shots(_person(rng), rng))
    conn = sqlite3.connect(str(tmp_path / "test.db"))
    columns = {row[1] for row in conn.execute("PRAGMA table_info(embeddings)")}
    conn.close()
    assert columns == {"id", "employee_id", "vector", "is_template"}


def test_wrong_dimension_raises(db):
    with pytest.raises(ValueError):
        db.enroll("A001", "Alice", [np.ones(10, dtype=np.float32)])


def test_delete_unknown_code_returns_false(db):
    assert db.delete("NOPE") is False


def test_enroll_without_embeddings_raises(db):
    with pytest.raises(ValueError):
        db.enroll("A001", "Alice", [])
    assert db.list_employees() == []


def test_failed_duplicate_enroll_leaves_first_intact(db, tmp_path):
    rng = np.random.default_rng(9)
    alice = _person(rng)
    db.enroll("A001", "Alice", _shots(alice, rng, n=5))
    with pytest.raises(ValueError):
        db.enroll("A001", "Impostor", _shots(_person(rng), rng, n=5))
    assert db.list_employees() == [("A001", "Alice")]
    conn = sqlite3.connect(str(tmp_path / "test.db"))
    n_rows = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    conn.close()
    assert n_rows == 6  # 5 samples + 1 template, nothing from the failed enroll
    assert db.identify(_shots(alice, rng, n=1)[0])[0] == "A001"


def test_threshold_must_come_from_the_caller(tmp_path):
    with pytest.raises(TypeError):
        FaceDatabase(tmp_path / "x.db")