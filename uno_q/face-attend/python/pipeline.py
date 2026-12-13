"""Detection -> liveness -> recognition -> emotion for each frame.

SmartAttend runs recognition for every face on every frame. The board is slower, so detection and
liveness run on every frame, but only ONE heavy job (recognition or emotion of one face) does:
the one that has waited longest past its due time. More faces therefore do not add heavy work.
"""
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from gallery import InMemoryGallery
from networks import META, Detector, Embedder, Emotion, Liveness
from tracker import IoUTracker

# Cosine similarity needed to accept a match. Higher: fewer strangers get a name, but more
# registered people show as Unknown. 0.50 is SmartAttend's plain-cosine value.
MATCH_THRESHOLD = 0.60
RECOGNITION_EVERY = 5  # Frames between checks once the votes agree on a name or on Unknown
EMOTION_EVERY = 5
VOTES = 5  # Recent recognitions that vote for the name...
VOTES_REQUIRED = 3  # ...and how many of them must agree
SAMPLE_SECONDS = 1.0  # Between two registration photos
REGISTER_TIMEOUT = 40.0


@dataclass
class Person:
    """What we know about one tracked face."""

    live: deque = field(default_factory=lambda: deque(maxlen=META["liveness"]["smooth"]))
    votes: deque = field(default_factory=lambda: deque(maxlen=VOTES))
    mismatches: int = 0
    frames: int = 0
    due: dict = field(default_factory=lambda: {"recognition": 0, "emotion": 1})  # Frame number of the next run
    announced: str | None = None
    score: float | None = None
    emotion: np.ndarray | None = None

    @property
    def name(self):
        winner = Counter(v for v in self.votes if v is not None).most_common(1)
        return winner[0][0] if winner and winner[0][1] >= VOTES_REQUIRED else None


class Pipeline:
    def __init__(self, emotion="resnet18", gallery_path=None):
        self.detector, self.liveness, self.embedder = Detector(), Liveness(), Embedder()
        self.emotion = Emotion(emotion)
        self.tracker = IoUTracker(iou_threshold=0.2, max_missed=5)  # Looser than SmartAttend: fewer frames per second
        self.people = {}
        self.timings = {}
        self.gallery_path = Path(gallery_path) if gallery_path else None
        self.lock = threading.Lock()
        self.registering = None  # (name, embeddings, start, last sample)
        self.message = ""
        self.gallery = self._load_gallery()

    # Registered people -------------------------------------------------------------------------

    def _load_gallery(self, skip=None):
        cfg = META["recognition"]
        gallery = InMemoryGallery("cosine", MATCH_THRESHOLD, cfg["top_k"], cfg["margin"])
        if self.gallery_path and self.gallery_path.exists():
            with np.load(self.gallery_path) as data:
                for name in data:
                    if name != skip:
                        gallery.enroll(name, name, list(data[name]))
        return gallery

    def _save_gallery(self, gallery):
        if self.gallery_path:
            self.gallery_path.parent.mkdir(parents=True, exist_ok=True)
            samples = {name: np.stack(gallery.samples_of(name)) for name in gallery.employees()}
            temporary = self.gallery_path.with_suffix(".tmp.npz")
            np.savez(temporary, **samples)
            temporary.replace(self.gallery_path)

    def names(self):
        return sorted(self.gallery.employees())

    def register(self, name):
        name = " ".join(name.replace("/", " ").replace("\\", " ").split())[:40]
        with self.lock:
            if not name or name == "file":
                self.message = "Enter a name first"
            elif name in self.gallery:
                self.message = f"{name} is already registered"
            else:
                now = time.monotonic()
                self.registering = (name, [], now, now)
                self.message = f"Registering {name}: look at the camera, then turn slightly left and right"

    def remove(self, name):
        with self.lock:
            if name not in self.gallery:
                return
            gallery = self._load_gallery(skip=name)
            self._save_gallery(gallery)
            self.gallery = gallery
            self.people.clear()
            self.message = f"Removed {name}"

    def _collect(self, real_faces):
        """Take one registration photo if there is exactly one good, real face. True if the network ran."""
        name, samples, start, last = self.registering
        cfg = META["registration"]
        now = time.monotonic()
        if now - start > REGISTER_TIMEOUT:
            self.registering = None
            self.message = f"Could not register {name}: need one real, sharp face and good light"
            return False
        if len(real_faces) != 1 or now - last < SAMPLE_SECONDS:
            return False
        face = real_faces[0]
        sharpness = cv2.Laplacian(cv2.cvtColor(face.crop, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
        if face.score < cfg["min_det_score"] or sharpness <= cfg["min_sharpness"]:
            self.message = f"Registering {name}: photo not clear enough, move closer or add light"
            return False
        samples.append(self.embedder.embed(face.crop))
        self.registering = (name, samples, start, now)
        self.message = f"Registering {name}: photo {len(samples)}/{cfg['samples']}, turn slightly left and right"
        if len(samples) == cfg["samples"]:
            self.gallery.enroll(name, name, samples)
            self._save_gallery(self.gallery)
            self.registering = None
            self.people.clear()
            self.message = f"Registered {name}"
        return True

    # One frame ---------------------------------------------------------------------------------

    def _timed(self, stage, function, *args):
        start = time.perf_counter()
        result = function(*args)
        self.timings[stage] += (time.perf_counter() - start) * 1000
        return result

    def process(self, frame):
        """Return (faces to draw, names recognised for the first time)."""
        with self.lock:
            return self._process(frame)

    def _process(self, frame):
        self.timings = dict.fromkeys(("detection", "liveness", "recognition", "emotion"), 0.0)
        faces = self._timed("detection", self.detector.detect, frame)
        ids = self.tracker.update([face.box for face in faces])
        for track in self.tracker.removed:
            self.people.pop(track, None)

        results, new, real_faces, waiting = [], [], [], []
        for track, face in zip(ids, faces):
            person = self.people.setdefault(track, Person())
            person.live.append(self._timed("liveness", self.liveness.score, face.crop))
            live = float(np.mean(person.live))
            result = {"box": face.box, "live": live, "real": live >= META["liveness"]["threshold"],
                      "name": None, "score": None, "emotion": None}
            results.append(result)
            if not result["real"]:
                self.people[track] = Person(live=person.live)  # A fake face never keeps a name
                continue
            real_faces.append(face)

            waiting.append((person, face, result))

        # A registration photo is heavy too, so it takes this frame's turn
        took_photo = self._timed("recognition", self._collect, real_faces) if self.registering else False
        if not took_photo:
            self._run_one_heavy_job(waiting)

        for person, _, result in waiting:
            person.frames += 1
            result.update(name=person.name, score=person.score)
            if person.emotion is not None:
                result["emotion"] = self.emotion.label(person.emotion)
            if person.name and person.name != person.announced:
                person.announced = person.name
                new.append(person.name)
        return results, new

    def _run_one_heavy_job(self, waiting):
        jobs = [(person.frames - due, kind == "recognition", i, kind)
                for i, (person, _, _) in enumerate(waiting) for kind, due in person.due.items() if person.frames >= due]
        if not jobs:
            return
        _, _, i, kind = max(jobs)
        person, face, _ = waiting[i]
        if kind == "recognition":
            self._timed("recognition", self._recognise, person, face)
        else:
            self._timed("emotion", self._read_emotion, person, face)

    def _read_emotion(self, person, face):
        probs = self.emotion.predict(face.crop)
        alpha = self.emotion.cfg["alpha"]
        person.emotion = probs if person.emotion is None else (1 - alpha) * person.emotion + alpha * probs
        person.due["emotion"] = person.frames + EMOTION_EVERY

    def _recognise(self, person, face):
        name, _, person.score = self.gallery.identify(self.embedder.embed(face.crop))
        before = person.name
        person.mismatches = person.mismatches + 1 if before and name != before else 0
        if person.mismatches >= 2:  # Somebody else took over this track
            person.votes.clear()
            person.mismatches = 0
            person.emotion, person.due["emotion"] = None, person.frames
        person.votes.append(name)
        unknown = len(person.votes) == VOTES and not any(person.votes)
        settled = unknown or (person.name is not None and person.mismatches == 0)
        person.due["recognition"] = person.frames + (RECOGNITION_EVERY if settled else 1)
