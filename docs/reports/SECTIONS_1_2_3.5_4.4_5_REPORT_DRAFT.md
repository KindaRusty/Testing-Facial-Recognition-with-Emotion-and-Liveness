# Draft for the Group Report: Sections 1, 2, 3.5, 4.4 and 5

**Author:** Nguyễn Thành Kiên (TV4: Integration, PM and report editing)
**Issue:** #55 (draft Sat 14 Nov, final Tue 24 Nov)
**Page budget:** 1 Introduction 0.5 p · 2 System Framework 1.25 p · 3.5 UI & Integration 0.75 p · 4.4 System Performance 0.25 p · 5 Conclusion 0.25 p
**Source evidence:** [`results/tables/system_performance.csv`](../../results/tables/system_performance.csv) (from `scripts/benchmark_pipeline.py`), [`results/tables/TV1/recognition_auc.csv`](../../results/tables/TV1/recognition_auc.csv), [`results/tables/emotion_results.csv`](../../results/tables/emotion_results.csv), [`configs/config.yaml`](../../configs/config.yaml), [`docs/SYSTEM_TEST_PLAN.md`](../SYSTEM_TEST_PLAN.md)

> Items marked **[TODO]** need a number or a result that does not exist yet (webcam threshold #22, the Milestone 2 system test and the GUI screenshot). Every other number traces back to the files above or to [`results/tables/liveness_eval.csv`](../../results/tables/liveness_eval.csv).

---

## 1. Introduction

Attendance in most workplaces is still recorded with ID cards, PINs or sign-in sheets. All of these can be shared or forged: a colleague can swipe someone else's card. Face recognition removes the token, because the credential is the person. However, a camera-based system adds two problems that a card reader does not have. First, the set of people who walk past the camera is **open**: the system meets visitors who were never registered, so it cannot simply pick the closest of N known classes. It has to decide whether two faces belong to the same person (verification) and reject everyone else. Second, a face can be **presented** instead of being present: a printed photo or a phone screen held up to the camera must not be logged as attendance.

This project builds **SmartAttend**, a real-time attendance system for a laptop webcam that addresses both problems and also reports the employee's emotion, as a basis for workplace sentiment analysis. Our contributions are:

1. A **face-embedding model** trained on the course's Kaggle face dataset. We compare a classification loss (Softmax) with metric-learning losses (Triplet with batch-hard mining; ArcFace) and compare cosine with Euclidean matching using ROC/AUC on the verification pairs (Section 4.1).
2. A **liveness (anti-spoofing) model**, trained on public spoof data and on recordings we made of printed-photo and screen-replay attacks (Section 4.2).
3. An **emotion classifier** fine-tuned on FER-2013 (Section 4.3).
4. An **integrated desktop application** that runs the four models in one pipeline at ≥ 10 FPS on a laptop CPU, logs attendance only after the face has been both live and consistently identified over several frames, and guides unknown people through registration (Sections 2, 3.5 and 4.4).

Every model was trained or fine-tuned by the team. ImageNet weights were used only as the starting point for fine-tuning.

---

## 2. System Framework

### 2.1 Pipeline

[**Figure 1** — pipeline diagram: to draw from the flowchart below, with `plot_style` colours]

```
webcam 640×480 ─► Detection + alignment ─► Liveness ─┬─ SPOOF ─► red box; stop (no recognition, no emotion, no attendance)
 (BGR frame)       MediaPipe, 112×112 RGB  MobileNetV3 │
                                                       └─ REAL ──► Recognition ─► Emotion ─► attendance decision ─► GUI + SQLite log
                                                                   ResNet-18       ResNet-18   (per track)
                                                                   512-d embedding 7 classes
```

Each frame goes through four stages. The order is a design decision, not a convenience:

| Stage | Position | Why here |
|---|---|---|
| Detection + alignment | first | Every later model was trained on aligned crops. The detector box is enlarged by 60 % per side (`face.margin`) so that the crop matches the cropping of the training data. |
| **Liveness** | **before recognition** | A spoofed face is stopped before it can be identified, so a photo of an employee can never produce a check-in. It also saves computation: a rejected face skips the two heavier models after it. |
| Recognition | after liveness | Produces an L2-normalised 512-d embedding and matches it against the registered employees with cosine similarity. |
| **Emotion** | **after recognition** | The emotion is attached to a known employee, so it can be stored per person in `emotion_log` (input to the emotion-trend dashboard). Running it after liveness also means that no emotion is ever reported for a photo. |

### 2.2 Module interfaces

The four members developed their modules in parallel against one set of abstract interfaces (`src/smartattend/common/interfaces.py`). Each module could therefore be replaced by a **dummy** with the same signature until its real weights existed, and the application could be built and tested from week 1.

| Interface | Input | Output | Owner |
|---|---|---|---|
| `FaceDetector.detect` | BGR frame | list of `DetectedFace(box, 112×112 RGB crop, score)` | Trương Nam Hùng |
| `LivenessChecker.check` | 112×112 RGB crop | `LivenessResult(is_real, score)`, score = P(real) | Nguyễn Hữu Hiếu |
| `FaceEmbedder.embed` | 112×112 RGB crop | 512-d L2-normalised vector | Trương Nam Hùng |
| `EmotionClassifier.predict` | 112×112 RGB crop | `EmotionResult(label, probs over 7 classes)` | Bùi Tiến Hưng |

A model loader (`app/models_loader.py`) picks the real model for each module whose weights exist and falls back to the dummy otherwise, with a red warning bar in the window, so the demo can never run on a dummy without anyone noticing. All thresholds and paths are read from one file, `configs/config.yaml`.

### 2.3 Matching and the open-set decision

Recognition is a verification problem, so an identity is accepted only when three conditions hold:

1. **Similarity threshold.** The cosine score is at least the threshold. The threshold is 0.335, the operating point at FPR = 1 % on `verification_pairs_val` for the deployed model, triplet_v4_mask (the best triplet model, triplet_v4 with AUC 0.9648, fine-tuned with synthetic face masks; AUC 0.9630, TPR 0.600 at FPR = 1 %). [TODO: final value after the webcam threshold test, #22]
2. **Per-sample matching.** Each employee keeps all 8 registration embeddings, not only their mean. The person's score is the mean of their two best samples (`top_k: 2`), which tolerates small head turns.
3. **Margin and quality.** The best person must beat the second-best by at least 0.05 (`min_margin`). Crops with a low detector score (< 0.7) or a blurry crop (Laplacian variance ≤ 40) are shown as "Face unclear" instead of being guessed.

### 2.4 Registration flow

When a live face matches nobody for 2 s, a yellow "Unknown person" banner invites the person to register:

1. The user enters full name and employee ID.
2. The app captures **8 samples over about 3 s** while asking the person to turn their head slightly. A sample is accepted only if the face is REAL, the detector score is ≥ 0.8 and the crop is sharp (Laplacian variance > 80).
3. The new samples are checked against the database: if they already match an existing employee, the app warns "possibly already registered as X" instead of creating a duplicate.
4. The embeddings are stored in SQLite (`employees`, `embeddings`) and are used from the next frame on.

---

## 3.5 UI & Integration

**Thread architecture.** The application uses PyQt5 with two threads. A `VideoThread` (`QThread`) reads the webcam at 640×480, runs the whole pipeline and emits the frame, the per-face results and the FPS to the GUI thread through a Qt signal. The GUI thread only draws. No model ever runs on the GUI thread, so the window stays responsive even when inference is slow, and a model error is reported in the window instead of freezing it. Frames are emitted as `QImage` because `QPixmap` must only be created on the GUI thread.

**Display.** Each face gets a coloured box and a caption: green for an identified live employee, yellow for an unknown live person, red for a spoof. The side panel shows the name, employee ID and match score, a REAL/SPOOF badge with the liveness score, the emotion label and icon, the check-in time and today's list. [**Figure 5**: the main window with all real models. Left: an identified live employee (green box) and a phone-screen spoof (red box). Right: name, ID and match score, REAL/SPOOF badge with the liveness score, emotion icon, check-in time and today's list. TODO: insert the screenshot]

**Tracking.** An IoU tracker (IoU ≥ 0.3, a track survives 5 missed frames) gives each face a track ID that stays the same across frames. All temporal logic is kept per track, so two people in front of the camera never share state, and a newcomer never inherits the previous person's votes.

**Attendance logic.** A single frame is never enough to log attendance. A check-in is written only when the same track satisfies all of:

1. liveness is REAL for **8 consecutive frames**; one SPOOF frame resets the count;
2. the same employee wins **at least 5 of the last 8** identity votes (majority vote over the track);
3. that employee has **no check-in in the last 30 minutes**. The cooldown is also checked against the database, so restarting the app does not log everyone twice.

The label shown on screen is the track's vote winner rather than the single-frame match, so the name does not flicker between people, and one lucky frame of a stranger does not turn the box green. If a track's face stops matching its voted identity for several frames (for example, a different person steps into the same spot), the track's votes are reset.

**Logs.** Every check-in is stored in the `attendance` table with the match score, liveness score and emotion at that moment. The emotion of each identified employee is stored in `emotion_log` at most once every 10 s; this feeds the emotion-trend dashboard (Bùi Tiến Hưng's innovation).

---

## 4.4 System Performance

**Speed.** We measured the full pipeline with `scripts/benchmark_pipeline.py`, which runs exactly the application's pipeline (640×480 webcam frames, all three real models) without the window and records the time spent in each stage. Table X shows the results on the demo laptop (Intel Core i5-12450HX, PyTorch with 4 threads, no GPU), measured live from the webcam: 600 frames with one face, and 300 frames with two faces (the webcam frame tiled side by side).

| Stage | 1 face: mean ms/frame | 1 face: p95 | 2 faces: mean ms/frame | 2 faces: p95 |
|---|---|---|---|---|
| Detection (MediaPipe) | 3.0 | 4.1 | 3.9 | 6.1 |
| Liveness (MobileNetV3-Small) | 9.8 | 15.1 | 22.0 | 34.4 |
| Recognition (ResNet-18 triplet) | 13.2 | 20.9 | 37.1 | 85.0 |
| Emotion (ResNet-18, every 3rd frame) | 3.8 | 15.4 | 10.7 | 56.0 |
| **Total / processing FPS** | **29.9 ms / 33 FPS** | 50.4 ms | **73.7 ms / 14 FPS** | 160.0 ms |

*Source: `results/tables/system_performance.csv` (14 Nov). Processing FPS = 1000 / mean total time per frame; camera capture and drawing are not included, and the webcam itself delivers at most 30 frames per second.*

Recognition is the most expensive stage, followed by liveness: both run on every face in every frame, liveness because it gates everything after it. Running emotion only every third frame (`every_n_frames: 3`) cuts its average cost to 3.8 ms per frame, although a frame on which it runs still costs about 15 ms more (the p95 column). The cached label is reused in between, which is invisible to the user because expressions change more slowly than 10 frames per second. With two faces the mean cost per frame grows about 2.5×, and the slowest frames (p95, 160 ms) are those where emotion runs for both faces at once. The mean still gives 14 FPS, above the 10 FPS target, so we did not need the further optimisation of computing embeddings only every few frames; running emotion for different faces on different frames would smooth out the remaining spikes.

**System test.** [TODO: results of the 10 test cases in `docs/SYSTEM_TEST_PLAN.md` from the Milestone 2 review (Sun 15 Nov), e.g. "9/10 passed; TC0X failed because …"; TC09: FPS and RAM over 10 minutes.]

---

## 5. Conclusion & Future Work

SmartAttend shows that a complete attendance system can be built from models a small team trains itself and still run in real time on a laptop CPU. The triplet-loss embedding reached the best AUC of the three losses on the verification pairs (0.9648, against 0.9507 for Softmax and 0.9336 for ArcFace) and kept 0.9630 after the masked fine-tune that the application uses, the fine-tuned ResNet-18 reached 66.69 % accuracy on FER-2013, and the liveness model (MobileNetV3-Small fine-tuned on a CelebA-Spoof subset and our own recordings) reached an ACER of 1.2 % on the team member held out from training (APCER 2.4 %, BPCER 0 %) and 16.2 % on the CelebA-Spoof test subset. The integrated pipeline runs at 33 FPS with one face and 14 FPS with two faces. Placing liveness before recognition, and requiring several consecutive live frames and a majority identity vote before logging, turns individually imperfect models into a check-in decision that is hard to fool with a single frame.

The main limitations are the domain gap between the training datasets and our own webcam, and a small number of test subjects (Section 4.5). Future work: (1) collect webcam data from more people and lighting conditions to re-tune the recognition threshold; (2) defend against video-replay attacks with challenge-response liveness (blink or head turn); (3) move inference to a GPU or a quantised model to support several cameras.
