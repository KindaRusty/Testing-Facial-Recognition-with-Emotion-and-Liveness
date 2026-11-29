"""Webcam domain adaptation of the face embedder (Kien's innovation).

Problem
    The deployed embedder (triplet_v4_mask) was trained on the course dataset only. On our
    webcam, different team members score close to each other (visit centroids up to 0.68
    cosine) and some frames are given to the wrong member, which led to wrong check-ins.

Method
    Fine-tune the upper layers of the embedder with batch-hard triplet loss on webcam crops of
    team members, where each person's positives are drawn from DIFFERENT lighting/distance
    clips, so the loss pulls one person's bright, dim and dark frames together. Two regularisers
    keep the model general (it must still work for employees it never saw):
      * every batch also holds CelebA-Spoof live identities (many people, another camera domain);
      * embedding distillation: on the CelebA images the student is kept close to the frozen
        original model, L_kd = mean(1 - cos(f(x), f0(x))).
    L = L_triplet(webcam + CelebA) + lambda_kd * L_kd

Evaluation (no test person is ever trained on)
    Leave-one-person-out: for each member H, fine-tune on the other members only, then score H's
    frames with the app's own matching rule (all samples kept, top-k = 2, threshold, margin).
    Registration = 8 sharp frames from the first 40 % of H's bright_near clip; probes = the second
    half of bright_near and every other clip, so probe and gallery frames never sit next to each
    other in time. A CelebA-Spoof test verification set (unseen subjects) checks forgetting.

Run from the repository root:
    python -m smartattend.recognition.webcam_adapt lopo  --steps 300
    python -m smartattend.recognition.webcam_adapt final --steps 300
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torchvision import transforms as T

from smartattend.recognition.dataset import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform, seed_everything
from smartattend.recognition.losses import BatchHardTripletLoss
from smartattend.recognition.models import EmbeddingNet

REPO = Path(__file__).resolve().parents[3]
WEBCAM_ROOT = REPO / "data" / "processed" / "spoof_self" / "real"
CELEBA_ROOT = REPO / "data" / "processed" / "spoof_celeba"
BASE_WEIGHTS = REPO / "weights" / "recognition" / "triplet_v4_mask_best.pth"
OUT_TABLES = REPO / "results" / "tables" / "TV4"
FOLD_DIR = REPO / "checkpoints" / "webcam_adapt"  # git-ignored (*.pth)

# App matching rule (configs/config.yaml, recognition: / app:)
THRESHOLD = 0.50
TOP_K = 2
MIN_MARGIN = 0.05
MIN_SHARPNESS = 40.0  # recognition quality gate
REG_SHARPNESS = 80.0  # registration quality gate
REG_SAMPLES = 8

_NAME = re.compile(r"^(?P<person>[A-Z]+)__(?P=person)_live_(?P<light>bright|dim|dark)_(?P<dist>near|far)__f(?P<f>\d+)\.jpg$")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Frame:
    path: Path
    person: str
    light: str
    dist: str
    index: int
    sharpness: float

    @property
    def clip(self) -> str:
        return f"{self.light}_{self.dist}"


def index_webcam(root: Path = WEBCAM_ROOT) -> list[Frame]:
    frames = []
    for p in sorted(root.glob("*.jpg")):
        m = _NAME.match(p.name)
        if not m:
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"))
        sharp = float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        frames.append(Frame(p, m["person"], m["light"], m["dist"], int(m["f"]), sharp))
    if not frames:
        raise FileNotFoundError(f"No webcam crops in {root} (run liveness/extract_frames.py first)")
    return frames


def split_registration(frames: list[Frame]) -> tuple[dict[str, list[Frame]], list[Frame]]:
    """Gallery (8 sharp frames from the first 40 % of bright_near) and probes for every person.

    Probes: second half of bright_near plus every other clip, only frames that pass the
    recognition sharpness gate (the app would show 'Face unclear' for the others).
    """
    gallery: dict[str, list[Frame]] = {}
    probes: list[Frame] = []
    for person in sorted({f.person for f in frames}):
        own = [f for f in frames if f.person == person]
        reg_clip = sorted((f for f in own if f.clip == "bright_near"), key=lambda f: f.index)
        if len(reg_clip) < 2 * REG_SAMPLES:
            raise ValueError(f"{person}: bright_near has only {len(reg_clip)} crops")
        early = [f for f in reg_clip[: int(0.4 * len(reg_clip))] if f.sharpness > REG_SHARPNESS]
        if len(early) < REG_SAMPLES:
            early = reg_clip[: int(0.4 * len(reg_clip))]
        pick = np.linspace(0, len(early) - 1, REG_SAMPLES).round().astype(int)
        gallery[person] = [early[i] for i in pick]
        second_half = reg_clip[len(reg_clip) // 2:]
        others = [f for f in own if f.clip != "bright_near"]
        probes += [f for f in second_half + others if f.sharpness > MIN_SHARPNESS]
    return gallery, probes


def index_celeba(split: str, root: Path = CELEBA_ROOT) -> dict[str, list[Path]]:
    """subject -> live image paths (CelebA-Spoof live crops, 112x112)."""
    by_subject: dict[str, list[Path]] = defaultdict(list)
    with open(root / "manifest.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] == split and row["label"] == "live":
                by_subject[row["subject"]].append(root / row["path"])
    return {s: p for s, p in by_subject.items() if len(p) >= 2}


def celeba_pairs(by_subject: dict[str, list[Path]], n_per_class: int = 3000, seed: int = 0):
    """Balanced genuine / impostor pairs from unseen subjects (fixed seed, same for every model)."""
    rng = random.Random(seed)
    subjects = sorted(by_subject)
    pos, neg = set(), set()
    while len(pos) < n_per_class:
        s = rng.choice(subjects)
        a, b = rng.sample(by_subject[s], 2)
        pos.add((a, b))
    while len(neg) < n_per_class:
        s1, s2 = rng.sample(subjects, 2)
        neg.add((rng.choice(by_subject[s1]), rng.choice(by_subject[s2])))
    return [(a, b, 1) for a, b in sorted(pos)] + [(a, b, 0) for a, b in sorted(neg)]


# --------------------------------------------------------------------------- #
# Model helpers
# --------------------------------------------------------------------------- #
def load_embedder(weights: Path = BASE_WEIGHTS) -> tuple[EmbeddingNet, dict]:
    meta = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
    model = EmbeddingNet(meta["backbone"], int(meta["emb_dim"]), pretrained=False,
                         remove_maxpool=bool(meta["remove_maxpool"]))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval(), meta


@torch.inference_mode()
def embed_paths(model: EmbeddingNet, paths: list[Path], input_size: int = 64, batch: int = 256) -> np.ndarray:
    model.eval()
    tf = build_eval_transform(input_size)
    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch]])
        out.append(F.normalize(model(x), dim=1).numpy())
    return np.concatenate(out).astype(np.float32)


def _tar_at_far(y: np.ndarray, s: np.ndarray, far: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(far, fpr, tpr))


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def person_scores(gal: dict[str, np.ndarray], e: np.ndarray) -> dict[str, float]:
    """App rule: each person's score = mean of their top-k registration-sample cosines."""
    return {p: float(np.sort(g @ e)[::-1][:TOP_K].mean()) for p, g in gal.items()}


def decide(scores: dict[str, float], threshold: float = THRESHOLD, margin: float = MIN_MARGIN) -> str | None:
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best, s = ranked[0]
    if s < threshold or (len(ranked) > 1 and s - ranked[1][1] < margin):
        return None
    return best


def evaluate_webcam(emb: dict[Path, np.ndarray], gallery: dict[str, list[Frame]], probes: list[Frame],
                    only: set[str] | None = None, threshold: float = THRESHOLD, margin: float = MIN_MARGIN,
                    scorer=person_scores) -> dict[str, float]:
    """Per-frame identification of probes (optionally only some people) against all galleries.

    scorer(gal, e) -> {person: score}; the default is the app's cosine top-k rule.
    """
    gal = {p: np.stack([emb[f.path] for f in fs]) for p, fs in gallery.items()}
    rows = [f for f in probes if only is None or f.person in only]
    correct = wrong = reject = unk_accept = 0
    y, s, gen_best, imp_best = [], [], [], []
    for f in rows:
        sc = scorer(gal, emb[f.path])
        d = decide(sc, threshold, margin)
        correct += d == f.person
        wrong += d is not None and d != f.person
        reject += d is None
        # open set: the same face when this person is NOT registered (a visitor)
        others = {p: v for p, v in sc.items() if p != f.person}
        unk_accept += decide(others, threshold, margin) is not None
        gen_best.append(sc[f.person])
        imp_best.append(max(others.values()))
        for p, v in sc.items():
            y.append(int(p == f.person))
            s.append(v)
    n = len(rows)
    y, s = np.array(y), np.array(s)
    return {
        "n_probes": n,
        "correct": correct / n,
        "wrong_person": wrong / n,
        "rejected": reject / n,
        "unknown_accepted": unk_accept / n,
        "auc": float(roc_auc_score(y, s)),
        "tar_far1": _tar_at_far(y, s),
        "genuine_mean": float(np.mean(gen_best)),
        "impostor_max_mean": float(np.mean(imp_best)),
        "gap": float(np.mean(gen_best) - np.mean(imp_best)),
    }


def _pair_scores(model: EmbeddingNet, pairs) -> tuple[np.ndarray, np.ndarray]:
    paths = sorted({p for a, b, _ in pairs for p in (a, b)})
    e = dict(zip(paths, embed_paths(model, paths)))
    y = np.array([lbl for _, _, lbl in pairs])
    s = np.array([float(e[a] @ e[b]) for a, b, _ in pairs])
    return y, s


def evaluate_celeba(model: EmbeddingNet, pairs) -> dict[str, float]:
    y, s = _pair_scores(model, pairs)
    return {"celeba_auc": float(roc_auc_score(y, s)), "celeba_tar_far1": _tar_at_far(y, s)}


def threshold_at_far(model: EmbeddingNet, pairs, far: float = 0.01) -> float:
    """Cosine threshold with FPR = far on CelebA-Spoof VALIDATION pairs: chosen per model without
    any webcam data, the same rule the team used on the course pairs (FPR = 1 %)."""
    y, s = _pair_scores(model, pairs)
    return float(np.quantile(s[y == 0], 1 - far))


# --------------------------------------------------------------------------- #
# Fine-tuning
# --------------------------------------------------------------------------- #
@dataclass
class FTConfig:
    steps: int = 300
    lr: float = 1e-4
    weight_decay: float = 1e-4
    margin: float = 0.3
    k_webcam: int = 8  # frames per member per batch, spread over clips
    p_celeba: int = 24  # CelebA identities per batch (0 = webcam only)
    k_celeba: int = 4
    kd_weight: float = 1.0  # 0 = no distillation
    trainable: tuple[str, ...] = ("layer3", "layer4")  # + the embedding head
    seed: int = 42


def _train_transform(input_size: int) -> T.Compose:
    # Same as the TV1 training transform, with a wider brightness range for dim / dark rooms
    return T.Compose([
        T.RandomResizedCrop(input_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.1),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _set_trainable(model: EmbeddingNet, trainable: tuple[str, ...]) -> list[torch.nn.Parameter]:
    params = []
    for name, p in model.named_parameters():
        on = name.startswith("head") or any(name.startswith(f"backbone.{t}") for t in trainable)
        p.requires_grad_(on)
        if on:
            params.append(p)
    return params


def _train_mode(model: EmbeddingNet, trainable: tuple[str, ...]) -> None:
    """Frozen blocks stay in eval mode so their BatchNorm statistics do not drift."""
    model.eval()
    model.head.train()
    for t in trainable:
        getattr(model.backbone, t).train()


def finetune(train_frames: list[Frame], celeba: dict[str, list[Path]], cfg: FTConfig,
             base: Path = BASE_WEIGHTS, log_every: int = 50) -> EmbeddingNet:
    seed_everything(cfg.seed)
    rng = random.Random(cfg.seed)
    student, meta = load_embedder(base)
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    params = _set_trainable(student, cfg.trainable)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps)
    loss_fn = BatchHardTripletLoss(cfg.margin)
    tf = _train_transform(int(meta["input_size"]))

    by_person_clip: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for f in train_frames:
        by_person_clip[f.person][f.clip].append(f.path)
    people = sorted(by_person_clip)
    subjects = sorted(celeba)
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        paths, labels = [], []
        for li, person in enumerate(people):
            clips = list(by_person_clip[person])
            rng.shuffle(clips)
            for j in range(cfg.k_webcam):  # round-robin over clips: positives span lighting/distance
                paths.append(rng.choice(by_person_clip[person][clips[j % len(clips)]]))
                labels.append(li)
        n_web = len(paths)
        if cfg.p_celeba:
            for si, s in enumerate(rng.sample(subjects, cfg.p_celeba)):
                imgs = celeba[s]
                pick = rng.sample(imgs, cfg.k_celeba) if len(imgs) >= cfg.k_celeba else rng.choices(imgs, k=cfg.k_celeba)
                paths += pick
                labels += [len(people) + si] * cfg.k_celeba
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths])
        y = torch.tensor(labels)

        _train_mode(student, cfg.trainable)
        emb = student(x)
        loss, stats = loss_fn(emb, y)
        kd = torch.zeros(())
        if cfg.kd_weight > 0 and cfg.p_celeba:
            with torch.no_grad():
                target = F.normalize(teacher(x[n_web:]), dim=1)
            kd = (1 - (F.normalize(emb[n_web:], dim=1) * target).sum(1)).mean()
            loss = loss + cfg.kd_weight * kd
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == 1:
            print(f"    step {step:4d}/{cfg.steps}  loss {loss.item():.4f}  kd {kd.item():.4f}  "
                  f"d_ap {stats['d_ap']:.3f}  d_an {stats['d_an']:.3f}  viol {stats['violating']:.2f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
    return student.eval()


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
VARIANTS = {
    # name: FTConfig overrides
    "webcam_only": dict(p_celeba=0, kd_weight=0.0),
    "webcam+celeba": dict(kd_weight=0.0),
    "webcam+celeba+kd": dict(),
}


def _row(model_name: str, fold: str, web: dict, cel: dict, cal: dict | None = None) -> dict:
    merged = {**web, **cel, **(cal or {})}
    return {"model": model_name, "held_out": fold,
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in merged.items()}}


def _calibrated(model, emb, gallery, probes, h, val_pairs) -> dict:
    thr = threshold_at_far(model, val_pairs)
    r = evaluate_webcam(emb, gallery, probes, {h}, threshold=thr)
    return {"cal_threshold": thr, **{f"cal_{k}": r[k] for k in ("correct", "wrong_person", "rejected",
                                                                "unknown_accepted")}}


def run_lopo(steps: int, variants: list[str], out: Path) -> None:
    frames = index_webcam()
    gallery, probes = split_registration(frames)
    people = sorted(gallery)
    celeba_train = index_celeba("train")
    pairs = celeba_pairs(index_celeba("test"))
    val_pairs = celeba_pairs(index_celeba("val"), seed=1)
    print(f"webcam: {len(frames)} crops, {len(probes)} probes, people {people}; "
          f"CelebA train {len(celeba_train)} ids, {len(pairs)} test pairs")

    rows = []
    base, _ = load_embedder()
    all_paths = sorted({f.path for f in frames})
    base_emb = dict(zip(all_paths, embed_paths(base, all_paths)))
    base_cel = evaluate_celeba(base, pairs)
    for h in people:
        rows.append(_row("baseline", h, evaluate_webcam(base_emb, gallery, probes, {h}), base_cel,
                         _calibrated(base, base_emb, gallery, probes, h, val_pairs)))
        print("baseline", rows[-1])
    for v in variants:
        cfg = FTConfig(steps=steps, **VARIANTS[v])
        for h in people:
            print(f"== {v}: held-out {h}, training on {[p for p in people if p != h]}")
            fold_weights = FOLD_DIR / f"{v}_without_{h}.pth"
            if fold_weights.is_file():  # resume: a fold trained earlier with the same settings
                print(f"   reusing {fold_weights.name}")
                model, _ = load_embedder(fold_weights)
            else:
                model = finetune([f for f in frames if f.person != h], celeba_train, cfg)
                save_weights(model, fold_weights, f"leave-one-person-out fold: {v}, {steps} steps, {h} never seen")
            emb = dict(zip(all_paths, embed_paths(model, all_paths)))
            rows.append(_row(v, h, evaluate_webcam(emb, gallery, probes, {h}), evaluate_celeba(model, pairs),
                             _calibrated(model, emb, gallery, probes, h, val_pairs)))
            print(v, rows[-1], flush=True)
            _write(rows, out)
    _write(rows, out)
    _summary(rows)


def _write(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _summary(rows: list[dict]) -> None:
    keys = ["correct", "wrong_person", "rejected", "unknown_accepted", "auc", "tar_far1", "gap",
            "celeba_auc", "celeba_tar_far1", "cal_correct", "cal_wrong_person", "cal_unknown_accepted"]
    print("\nmean over held-out people (probe-weighted for rates)")
    for m in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == m]
        n = sum(r["n_probes"] for r in rs)
        agg = {k: sum(r[k] * r["n_probes"] for r in rs) / n for k in keys}
        print(f"  {m:18s} " + "  ".join(f"{k} {agg[k]:.4f}" for k in keys))


def run_final(steps: int, variant: str, out_weights: Path) -> None:
    model = finetune(index_webcam(), index_celeba("train"), FTConfig(steps=steps, **VARIANTS[variant]))
    save_weights(model, out_weights, (
        f"Webcam domain adaptation of {BASE_WEIGHTS.name} (smartattend.recognition.webcam_adapt, "
        f"variant {variant}, {steps} steps, layer3+layer4+head trained on all 4 members + CelebA-Spoof live)."))
    print(f"saved {out_weights}")


def run_replay(variant: str, out: Path) -> None:
    """Check-in replay: baseline model vs the leave-one-person-out models of `variant`."""
    gallery, _ = split_registration(index_webcam())
    rows = replay_checkins({p: BASE_WEIGHTS for p in gallery}, gallery)
    rows += replay_checkins({p: FOLD_DIR / f"{variant}_without_{p}.pth" for p in gallery}, gallery)
    _write(rows, out)
    for w in dict.fromkeys(r["weights"].split("_without_")[0] for r in rows):
        rs = [r for r in rows if r["weights"].startswith(w)]
        delays = [r["seconds_to_checkin"] for r in rs if r["seconds_to_checkin"] is not None]
        print(f"  {w:24s} correct {sum(r['correct_checkin'] for r in rs)}/{len(rs)}  "
              f"wrong check-ins {sum(r['wrong_checkins'] for r in rs)}  "
              f"median delay {np.median(delays) if delays else float('nan'):.2f}s")


def save_weights(model: EmbeddingNet, out_weights: Path, note: str) -> None:
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_weights)
    meta = json.loads(BASE_WEIGHTS.with_suffix(".json").read_text(encoding="utf-8"))
    meta.update(run_name=out_weights.stem, note=note)
    out_weights.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# End-to-end check-in replay through the application's Pipeline class
# --------------------------------------------------------------------------- #
class _CropFeed:
    """FaceDetector stand-in: returns the crop the app's MediaPipe detector made for this frame.

    The crops in WEBCAM_ROOT were cut from the raw videos with the app's own detector and
    margin (liveness/extract_frames.py, every 5th frame); frames without a crop had no face.
    Everything after detection (tracker, liveness smoothing, recognition gate, identity vote,
    track reset, cooldown) is the real Pipeline code.
    """

    BOX = (200, 120, 240, 240)

    def __init__(self):
        self.next_face: np.ndarray | None = None

    def detect(self, frame_bgr):
        from smartattend.common.interfaces import DetectedFace

        face, self.next_face = self.next_face, None
        return [] if face is None else [DetectedFace(self.BOX, face, 0.95)]


def _build_replay_pipeline(weights: Path, db_path: Path, clock, gallery_factory=None):
    from smartattend.app.attendance import AttendanceDecider
    from smartattend.app.attendance_db import AttendanceDB
    from smartattend.app.gallery import InMemoryGallery
    from smartattend.app.models_loader import load_models
    from smartattend.app.pipeline import Pipeline
    from smartattend.app.tracker import IoUTracker
    from smartattend.common.config import load_config

    cfg = copy.deepcopy(load_config())
    cfg["recognition"]["weights"] = str(weights)
    rec, app = cfg["recognition"], cfg["app"]
    models = load_models(cfg)
    if models.warnings:
        raise RuntimeError(f"model loading problem: {models.warnings}")
    db = AttendanceDB(db_path)
    return Pipeline(
        detector=_CropFeed(), liveness=models.liveness, embedder=models.embedder, emotion=models.emotion,
        gallery=(gallery_factory(models.embedder) if gallery_factory else
                 InMemoryGallery(rec["metric"], rec["threshold"], rec["top_k"], rec["min_margin"])),
        emotion_every_n=cfg["emotion"]["every_n_frames"],
        tracker=IoUTracker(app["tracker_iou_threshold"], app["tracker_max_missed"]),
        attendance=AttendanceDecider.from_config(cfg, last_checkin=db.last_checkin),
        attendance_db=db, clock=clock,
        min_det_score=float(rec["min_det_score"]), min_sharpness=float(rec["min_sharpness"]),
        emotion_log_seconds=0, liveness_smooth_window=int(cfg["liveness"].get("smooth_window", 1)),
    )


def replay_checkins(weights_for: dict[str, Path], gallery: dict[str, list[Frame]],
                    distances: tuple[str, ...] = ("near",), gallery_factory=None, label: str | None = None) -> list[dict]:
    """Replay each person's live clips (crop every 5th frame of 60 fps = 12 fps) with a simulated clock.

    weights_for[H] is the recognition model used while H is in front of the camera (in the
    leave-one-person-out run, the model that never saw H). Everybody is registered from the same
    8 crops as in evaluate_webcam(). bright_near is replayed from its second half only, because
    the registration crops come from its first 40 %.
    """
    import tempfile
    from datetime import datetime, timedelta

    frames = index_webcam()
    clips: dict[tuple[str, str], dict[int, Path]] = defaultdict(dict)
    for f in frames:
        clips[(f.person, f.clip)][f.index] = f.path
    step = timedelta(seconds=5 / 60)
    now = [datetime(2026, 11, 2, 8, 0, 0)]
    tmp = Path(tempfile.mkdtemp(prefix="replay_"))
    pipes: dict[Path, object] = {}
    rows: list[dict] = []
    for person in sorted(weights_for):
        weights = weights_for[person]
        if weights not in pipes:
            pipe = _build_replay_pipeline(weights, tmp / f"db_{len(pipes)}.sqlite", lambda: now[0], gallery_factory)
            for p, fs in gallery.items():
                pipe.gallery.enroll(p, p, [pipe.embedder.embed(np.asarray(Image.open(f.path).convert("RGB")))
                                           for f in fs])
            pipes[weights] = pipe
        pipe = pipes[weights]
        for (who, clip), by_index in sorted(clips.items()):
            if who != person or clip.split("_")[1] not in distances:
                continue
            now[0] += timedelta(minutes=31)  # past the 30-minute attendance cooldown
            blank = np.zeros((480, 640, 3), np.uint8)
            for i in range(8):  # no face for 8 frames: the previous clip's track is removed
                pipe(i, blank)
            start = now[0]
            last = max(by_index)
            first = last // 2 if clip == "bright_near" else 0
            first -= first % 5
            first_live = first_right = None
            for idx in range(first, last + 1, 5):
                now[0] += step
                path = by_index.get(idx)
                pipe.detector.next_face = None if path is None else np.asarray(Image.open(path).convert("RGB"))
                res = pipe(idx, blank)
                if first_live is None and any(r.liveness.is_real for r in res):
                    first_live = now[0]
                if first_right is None and any(r.new_checkin and r.employee_id == person for r in res):
                    first_right = now[0]  # the database keeps whole seconds only
            logged = pipe.attendance_db.attendance_between(start, now[0] + timedelta(seconds=1))
            right = [ts for ts, emp, *_ in logged if emp == person]
            delay = (first_right - first_live).total_seconds() if first_right and first_live else None
            rows.append({"weights": label or weights.stem, "person": person, "clip": clip,
                         "frames": len(range(first, last + 1, 5)),
                         "correct_checkin": int(bool(right)),
                         "wrong_checkins": sum(emp != person for _, emp, *_ in logged),
                         "wrong_ids": ";".join(emp for _, emp, *_ in logged if emp != person),
                         "seconds_to_checkin": None if delay is None else round(delay, 2)})
            print("   ", rows[-1], flush=True)
    for pipe in pipes.values():
        pipe.close()
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lo = sub.add_parser("lopo", help="leave-one-person-out comparison")
    lo.add_argument("--steps", type=int, default=300)
    lo.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    lo.add_argument("--out", type=Path, default=OUT_TABLES / "webcam_adapt_lopo.csv")
    fi = sub.add_parser("final", help="train on every member and save deployable weights")
    fi.add_argument("--steps", type=int, default=300)
    fi.add_argument("--variant", default="webcam+celeba+kd", choices=list(VARIANTS))
    fi.add_argument("--out", type=Path, default=REPO / "weights" / "recognition" / "triplet_v4_mask_webcam.pth")
    rp = sub.add_parser("replay", help="end-to-end check-in replay (needs the lopo fold weights)")
    rp.add_argument("--variant", default="webcam+celeba+kd", choices=list(VARIANTS))
    rp.add_argument("--out", type=Path, default=OUT_TABLES / "webcam_adapt_replay.csv")
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    if a.cmd == "lopo":
        run_lopo(a.steps, a.variants, a.out)
    elif a.cmd == "replay":
        run_replay(a.variant, a.out)
    else:
        run_final(a.steps, a.variant, a.out)


if __name__ == "__main__":
    sys.exit(main())
