"""Registrations survive an app restart (app/gallery_store.py), but only for the same recognition model."""

import os
import sqlite3

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from smartattend.app.gallery import InMemoryGallery  # noqa: E402
from smartattend.app.gallery_store import GalleryStore, model_tag  # noqa: E402
from smartattend.common.dummy import DummyEmbedder  # noqa: E402
from smartattend.common.interfaces import EMBEDDING_DIM  # noqa: E402

TAG = "triplet_v4_mask_best.pth:45850370"


def embeddings(seed, n=8):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=EMBEDDING_DIM)
    return [(base + 0.05 * rng.normal(size=EMBEDDING_DIM)).astype(np.float32) for _ in range(n)]


@pytest.fixture
def db(tmp_path):
    return tmp_path / "smartattend.db"


def test_saved_people_are_recognised_after_a_restart(db):
    store = GalleryStore(db, TAG)
    store.save("EMP001", "Jane Doe", embeddings(1))
    store.save("EMP002", "John Smith", embeddings(2))
    store.close()

    gallery = InMemoryGallery("cosine", 0.45, top_k=2)  # a fresh app start
    store = GalleryStore(db, TAG)
    assert store.load_into(gallery) is None
    assert gallery.employees() == {"EMP001": "Jane Doe", "EMP002": "John Smith"}
    assert gallery.identify(embeddings(1, n=1)[0])[0] == "EMP001"
    assert gallery.identify(embeddings(2, n=1)[0])[0] == "EMP002"
    store.close()


def test_people_from_another_model_are_not_loaded(db):
    old = GalleryStore(db, "triplet_v2_best.pth:45849705")
    old.save("EMP001", "Jane Doe", embeddings(1))
    old.close()

    gallery = InMemoryGallery()
    store = GalleryStore(db, TAG)
    warning = store.load_into(gallery)
    assert len(gallery) == 0
    assert "another recognition model" in warning and "EMP001" in warning

    store.save("EMP001", "Jane Doe", embeddings(3))  # registering again replaces the old row
    gallery = InMemoryGallery()
    assert store.load_into(gallery) is None and "EMP001" in gallery
    assert len(store.face_db.samples()) == 1
    store.close()


def test_people_saved_before_model_tags_existed_are_skipped(db):
    from smartattend.recognition.face_db import FaceDatabase

    legacy = FaceDatabase(db, threshold=0.45)
    legacy.enroll("OLD1", "Legacy", embeddings(4))
    legacy.close()

    gallery = InMemoryGallery()
    store = GalleryStore(db, TAG)
    assert "OLD1" in store.load_into(gallery)
    assert len(gallery) == 0
    store.close()


def test_samples_round_trip(db):
    store = GalleryStore(db, TAG)
    store.save("EMP001", "Jane Doe", embeddings(1, n=5))
    [(code, name, samples)] = store.face_db.samples()
    assert (code, name, samples.shape, samples.dtype) == ("EMP001", "Jane Doe", (5, EMBEDDING_DIM), np.float32)
    assert np.allclose(np.linalg.norm(samples, axis=1), 1.0, atol=1e-5)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT model_tag FROM employee_models").fetchall() == [(TAG,)]
    store.close()


def test_model_tag(tmp_path):
    weights = tmp_path / "w.pth"
    weights.write_bytes(b"12345")
    assert model_tag(weights, object()) == "w.pth:5:8cb2237d0679"  # name : size : sha1[:12]
    assert model_tag(weights, DummyEmbedder()) == "dummy"  # dummy embeddings are never reloaded by a real model


def test_model_tag_tells_apart_two_models_with_the_same_name_and_size(tmp_path):
    # Two trainings of one architecture give same-size files (Hung/ and Kien/softmax_best.pth, 45,849,306 bytes)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, second = tmp_path / "a" / "best.pth", tmp_path / "b" / "best.pth"
    first.write_bytes(b"model one")
    second.write_bytes(b"model two")
    assert model_tag(first, object()) != model_tag(second, object())


def test_people_saved_with_the_old_name_size_tag_are_kept_and_retagged(db):
    old = GalleryStore(db, TAG)  # what earlier versions saved: name:size
    old.save("EMP001", "Jane Doe", embeddings(1))
    old.close()

    new_tag = TAG + ":0123456789ab"
    gallery = InMemoryGallery()
    store = GalleryStore(db, new_tag)
    assert store.load_into(gallery) is None and "EMP001" in gallery  # nobody has to register again
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT model_tag FROM employee_models").fetchall() == [(new_tag,)]
    store.close()

    other = GalleryStore(db, TAG + ":ffffffffffff")  # same name and size, different content: not loaded
    assert "EMP001" in other.load_into(InMemoryGallery())
    other.close()


def test_main_window_saves_a_new_registration(db):
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication

    from smartattend.app.main_window import MainWindow
    from smartattend.app.pipeline import FaceResult
    from smartattend.common.config import load_config
    from smartattend.common.interfaces import FACE_SIZE, LivenessResult

    app = QApplication.instance() or QApplication([])  # noqa: F841

    class FakePipeline:
        def __init__(self, gallery, store):
            self.gallery, self.gallery_store = gallery, store

        def __call__(self, frame_idx, frame):
            return []

    store = GalleryStore(db, TAG)
    cfg = load_config()
    cfg["app"].update(registration_countdown_seconds=0, registration_interval_seconds=0)
    window = MainWindow(cfg, FakePipeline(InMemoryGallery(), store))
    window.buttons["Register"].click()
    dialog = window.register_dialog
    dialog.name_edit.setText("Jane Doe")
    dialog.id_edit.setText("EMP009")
    dialog.start_button.click()
    crop = np.random.default_rng(9).integers(0, 256, (FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
    for embedding in embeddings(9):
        window.video_thread._feed_registration([
            FaceResult((0, 0, FACE_SIZE, FACE_SIZE), 0.95, LivenessResult(True, 0.95),
                       face=crop, embedding=embedding),
        ])

    assert "EMP009" in window.gallery
    assert [code for code, _, _ in store.face_db.samples()] == ["EMP009"]
    window.close()
    store.close()
