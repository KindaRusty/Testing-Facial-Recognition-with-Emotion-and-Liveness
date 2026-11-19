import numpy as np

from smartattend.app.gallery import InMemoryGallery

RNG = np.random.default_rng(0)


def unit(v):
    return v / np.linalg.norm(v)


FACE = unit(RNG.normal(size=512))
OTHER = unit(RNG.normal(size=512))


def samples(base, n=3):
    return [unit(base + 0.02 * RNG.normal(size=512)) for _ in range(n)]


def hat(noise=0.6):
    return unit(FACE + noise * unit(RNG.normal(size=512)))


def make_gallery():
    gallery = InMemoryGallery("cosine", threshold=0.3, top_k=2, min_margin=0.05)
    gallery.enroll("E1", "Ann", samples(FACE))
    gallery.enroll("E2", "Bob", samples(OTHER))
    return gallery


def rows(gallery, employee_id):
    return gallery._people[employee_id][1].shape[0]


def test_confident_login_adds_one_adaptive_sample_then_moves_it():
    gallery = make_gallery()

    assert gallery.adapt("E1", hat(0.3))
    assert rows(gallery, "E1") == 4  # 3 registration samples + 1 adaptive template
    assert gallery.adapt("E1", hat(0.3))
    assert rows(gallery, "E1") == 4  # the same row is updated, nothing grows


def test_adaptive_sample_is_unit_length():
    gallery = make_gallery()
    gallery.adapt("E1", hat(0.3))

    assert abs(float(np.linalg.norm(gallery._people["E1"][1][-1])) - 1.0) < 1e-5


def test_score_for_the_new_look_rises_after_updates():
    gallery = make_gallery()
    probe = hat(0.6)
    before = gallery.score_of("E1", probe)

    applied = sum(gallery.adapt("E1", hat(0.6)) for _ in range(20))

    assert applied > 0
    assert gallery.score_of("E1", probe) > before


def test_wrong_person_unknown_id_and_impostor_do_not_adapt():
    gallery = make_gallery()

    assert not gallery.adapt("E2", hat(0.3))  # the face is Ann's, not Bob's
    assert not gallery.adapt("NOPE", hat(0.3))
    assert not gallery.adapt("E1", unit(RNG.normal(size=512)))  # stranger
    assert rows(gallery, "E1") == 3 and rows(gallery, "E2") == 3


def test_score_below_threshold_plus_margin_does_not_adapt():
    strict = InMemoryGallery("cosine", threshold=0.95, top_k=2, min_margin=0.0)
    strict.enroll("E1", "Ann", samples(FACE))

    assert not strict.adapt("E1", hat(0.3))
    assert rows(strict, "E1") == 3


def test_ambiguous_between_two_people_does_not_adapt():
    gallery = InMemoryGallery("cosine", threshold=0.3, top_k=2, min_margin=0.05)
    gallery.enroll("E1", "Ann", samples(FACE))
    gallery.enroll("E2", "Twin", samples(FACE))  # look-alike: the margin rule rejects the match

    assert not gallery.adapt("E1", hat(0.1))