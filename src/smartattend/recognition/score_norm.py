"""Cohort score normalisation (S-norm / AS-norm) for the face embedder (Kien's innovation).

Problem
    On our webcam, a face often scores high against EVERY registered person (lighting and camera
    make all webcam faces look alike to the embedder), so one fixed cosine threshold either lets
    wrong people through or rejects the right one.

Method (no retraining; the embedder is unchanged)
    A cohort of strangers - one mean embedding per CelebA-Spoof training identity - tells us how
    "similar to everybody" a face is. A raw cosine s between probe e and registration sample t
    is rescaled by both sides' cohort statistics:

        S(e, t) = 1/2 * [ (s - mu_e) / sigma_e  +  (s - mu_t) / sigma_t ]

    mu_x, sigma_x = mean / std of x's cosines to the cohort (S-norm), or to its K closest cohort
    members only (adaptive S-norm, AS-norm). A person's score is the mean of their top-k
    normalised sample scores, as in the app. Thresholds are chosen on CelebA-Spoof VALIDATION
    pairs (subjects disjoint from the cohort), never on webcam data, and no webcam person is used
    to build anything, so every webcam number is a clean test.

Run from the repository root:
    python -m smartattend.recognition.score_norm eval           # the comparison table
    python -m smartattend.recognition.score_norm build-cohort   # the cohort file the app loads
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from smartattend.recognition import webcam_adapt as wa


class CohortNorm:
    """S-norm (top_k=None) or AS-norm (top_k=K) against a fixed cohort of L2-normalised embeddings."""

    def __init__(self, cohort: np.ndarray, top_k: int | None = None):
        if cohort.ndim != 2 or len(cohort) < 2:
            raise ValueError("cohort must be (N >= 2, dim)")
        if top_k is not None and not 2 <= top_k <= len(cohort):
            raise ValueError(f"top_k must be in [2, {len(cohort)}], got {top_k}")
        self.cohort = cohort.astype(np.float32)
        self.top_k = top_k

    def stats(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mu, sigma) for each row of x (n, dim)."""
        c = np.atleast_2d(x) @ self.cohort.T
        if self.top_k is not None:
            c = -np.sort(-c, axis=1)[:, : self.top_k]
        return c.mean(axis=1), c.std(axis=1) + 1e-6

    def normalise(self, s: np.ndarray, mu_e, sd_e, mu_t, sd_t) -> np.ndarray:
        return 0.5 * ((s - mu_e) / sd_e + (s - mu_t) / sd_t)

    def pair_scores(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Normalised scores of row-aligned pairs a[i], b[i]."""
        s = (a * b).sum(axis=1)
        return self.normalise(s, *self.stats(a), *self.stats(b))

    def scorer(self, gallery_stats: dict[str, tuple[np.ndarray, np.ndarray]]) -> Callable:
        """scorer(gal, e) for webcam_adapt.evaluate_webcam, with precomputed gallery statistics."""

        def score(gal: dict[str, np.ndarray], e: np.ndarray) -> dict[str, float]:
            mu_e, sd_e = self.stats(e)
            out = {}
            for p, g in gal.items():
                mu_t, sd_t = gallery_stats[p]
                z = self.normalise(g @ e, mu_e[0], sd_e[0], mu_t, sd_t)
                out[p] = float(np.sort(z)[::-1][: wa.TOP_K].mean())
            return out

        return score


def make_normalised_gallery(norm: CohortNorm, threshold: float, margin: float):
    """InMemoryGallery whose person scores are cohort-normalised (drop-in for the app Pipeline)."""
    from smartattend.app.gallery import InMemoryGallery

    class NormalisedGallery(InMemoryGallery):
        def __init__(self):
            super().__init__("cosine", threshold, wa.TOP_K, margin)
            self._stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def enroll(self, employee_id, name, embeddings):
            super().enroll(employee_id, name, embeddings)
            self._stats[employee_id] = norm.stats(self._people[employee_id][1])

        def _person(self, employee_id: str, embedding: np.ndarray, e_stats) -> float:
            samples = self._people[employee_id][1]
            z = norm.normalise(samples @ embedding, e_stats[0][0], e_stats[1][0], *self._stats[employee_id])
            return float(np.sort(z)[::-1][: self.top_k].mean())

        def rank(self, embedding):
            e = np.asarray(embedding, np.float32).reshape(-1)
            e_stats = norm.stats(e)
            return sorted(((self._person(pid, e, e_stats), pid, name) for pid, (name, _) in self._people.items()),
                          reverse=True)

        def score_of(self, employee_id, embedding):
            if employee_id not in self._people:
                return None
            e = np.asarray(embedding, np.float32).reshape(-1)
            return self._person(employee_id, e, norm.stats(e))

    return NormalisedGallery()


def cohort_from_celeba(model, by_subject: dict[str, list[Path]]) -> np.ndarray:
    """One L2-normalised mean embedding per identity."""
    subjects = sorted(by_subject)
    paths = [p for s in subjects for p in by_subject[s]]
    emb = wa.embed_paths(model, paths)
    out, i = [], 0
    for s in subjects:
        n = len(by_subject[s])
        m = emb[i:i + n].mean(axis=0)
        out.append(m / np.linalg.norm(m))
        i += n
    return np.stack(out).astype(np.float32)


def _pair_embeddings(model, pairs):
    paths = sorted({p for a, b, _ in pairs for p in (a, b)})
    e = dict(zip(paths, wa.embed_paths(model, paths)))
    a = np.stack([e[x] for x, _, _ in pairs])
    b = np.stack([e[y] for _, y, _ in pairs])
    return a, b, np.array([lbl for _, _, lbl in pairs])


def far_of(neg_scores: np.ndarray, threshold: float) -> float:
    return float((neg_scores >= threshold).mean())


def threshold_for_far(neg_scores: np.ndarray, far: float) -> float:
    return float(np.quantile(neg_scores, 1 - far))


def run(out: Path, ks: tuple[int, ...] = (100, 300)) -> list[dict]:
    model, _ = wa.load_embedder()
    frames = wa.index_webcam()
    gallery, probes = wa.split_registration(frames)
    paths = sorted({f.path for f in frames})
    emb = dict(zip(paths, wa.embed_paths(model, paths)))
    cohort = cohort_from_celeba(model, wa.index_celeba("train"))
    va, vb, vy = _pair_embeddings(model, wa.celeba_pairs(wa.index_celeba("val"), seed=1))
    ta, tb, ty = _pair_embeddings(model, wa.celeba_pairs(wa.index_celeba("test")))
    print(f"cohort {cohort.shape}, {len(probes)} webcam probes, {len(vy)} val / {len(ty)} test CelebA pairs")

    raw_val = (va * vb).sum(1)
    far_deployed = far_of(raw_val[vy == 0], wa.THRESHOLD)  # FAR of the app's 0.50 on independent data
    raw_sd = float(np.std(np.concatenate([cohort @ emb[f.path] for f in probes[::10]])))
    print(f"app threshold {wa.THRESHOLD} = FAR {far_deployed:.5f} on CelebA-Spoof val; raw cohort sd {raw_sd:.3f}")

    methods: list[tuple[str, CohortNorm | None]] = [("raw cosine", None), ("S-norm", CohortNorm(cohort))]
    methods += [(f"AS-norm K={k}", CohortNorm(cohort, k)) for k in ks]
    rows = []
    for name, norm in methods:
        if norm is None:
            val_neg = raw_val[vy == 0]
            test_s = (ta * tb).sum(1)
            scorer, margin = wa.person_scores, wa.MIN_MARGIN
        else:
            val_neg = norm.pair_scores(va, vb)[vy == 0]
            test_s = norm.pair_scores(ta, tb)
            gstats = {}
            for p, fs in gallery.items():
                mu, sd = norm.stats(np.stack([emb[f.path] for f in fs]))
                gstats[p] = (mu, sd)
            scorer = norm.scorer(gstats)
            margin = wa.MIN_MARGIN / raw_sd  # the app's 0.05 cosine margin, in cohort-sd units
        base = {"method": name, "celeba_test_auc": float(roc_auc_score(ty, test_s)),
                "celeba_test_tar_far1": wa._tar_at_far(ty, test_s)}
        for op, far in (("far_deployed", far_deployed), ("far1", 0.01)):
            thr = threshold_for_far(val_neg, far)
            r = wa.evaluate_webcam(emb, gallery, probes, threshold=thr, margin=margin, scorer=scorer)
            per = {p: wa.evaluate_webcam(emb, gallery, probes, {p}, thr, margin, scorer) for p in sorted(gallery)}
            rows.append({**base, "operating_point": op, "val_far": far, "threshold": thr, "margin": margin, **r,
                         **{f"{p}_wrong": v["wrong_person"] for p, v in per.items()},
                         **{f"{p}_correct": v["correct"] for p, v in per.items()}})
            print(f"{name:14s} {op:12s} thr {thr:7.3f}  correct {r['correct']:.3f}  wrong {r['wrong_person']:.3f}  "
                  f"rejected {r['rejected']:.3f}  unk_acc {r['unknown_accepted']:.3f}  auc {r['auc']:.3f}  "
                  f"tar@far1 {r['tar_far1']:.3f}  | NHH wrong {per['NHH']['wrong_person']:.3f}  "
                  f"celeba tar@far1 {base['celeba_test_tar_far1']:.3f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    return rows


def build_cohort(weights: Path, out: Path) -> Path:
    """Save the cohort the app loads: one mean embedding per CelebA-Spoof TRAIN identity.

    The file stores the recognition model's tag (gallery_store.model_tag), so the app refuses a
    cohort made with another model instead of silently using wrong statistics.
    """
    from smartattend.app.gallery_store import model_tag

    model, _ = wa.load_embedder(weights)
    cohort = cohort_from_celeba(model, wa.index_celeba("train"))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, cohort=cohort, model_tag=model_tag(weights, model), source="CelebA-Spoof train live")
    print(f"saved {out}: {cohort.shape[0]} identities for {weights.name}")
    return out


def main(argv: list[str] | None = None) -> None:
    from smartattend.common.config import load_config, resolve

    rec = load_config()["recognition"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    ev = sub.add_parser("eval", help="compare raw cosine, S-norm and AS-norm on the webcam crops (default)")
    ev.add_argument("--out", type=Path, default=wa.OUT_TABLES / "score_norm_webcam.csv")
    ev.add_argument("--ks", type=int, nargs="+", default=[100, 300])
    bc = sub.add_parser("build-cohort", help="write the cohort file used by the app (recognition.cohort)")
    bc.add_argument("--weights", type=Path, default=Path(resolve(rec["weights"])))
    bc.add_argument("--out", type=Path, default=Path(resolve(rec.get("cohort", "weights/recognition/cohort.npz"))))
    a = ap.parse_args(argv)
    if a.cmd == "build-cohort":
        build_cohort(a.weights, a.out)
    else:
        run(getattr(a, "out", wa.OUT_TABLES / "score_norm_webcam.csv"), tuple(getattr(a, "ks", (100, 300))))


if __name__ == "__main__":
    main()
