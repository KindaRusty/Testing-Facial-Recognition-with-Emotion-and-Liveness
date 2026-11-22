<!--
SmartAttend group report: ONE file for the whole team (replaces the three *_REPORT_DRAFT.md files).
Who writes what, word budgets and the checklist of required content: docs/05_PHAN_CONG_REPORT.md.
Rules: stay inside your section and its word budget (text only; tables and figure captions do not count).
Every number must trace back to a file in results/ or configs/. Mark anything unverified as [TODO: ...].
Total budget ≈ 4,300 words of text + 6 tables + 4 figures ≈ 12 pages.
-->

# SmartAttend: Real-Time Attendance with Face Verification, Liveness and Emotion Recognition

COS30082 Applied Machine Learning · Group project · Trương Nam Hùng, Nguyễn Hữu Hiếu, Bùi Tiến Hưng, Nguyễn Thành Kiên

---

## 1. Introduction
<!-- Kiên · budget 200 words -->

Attendance in most workplaces is still recorded with ID cards or PINs, which a colleague can borrow. Face recognition removes the token, but a camera adds two problems a card reader does not have. First, the set of people is **open**: the system meets visitors who never registered, so it cannot pick the closest of N known classes; it must decide whether two faces belong to the same person and reject everyone else. Second, a face can be **presented** rather than present: a photo or a phone screen held up to the camera must not check anyone in.

SmartAttend is a real-time attendance system for a laptop webcam that addresses both problems and also shows each employee's emotion. Our contributions are:

1. face-embedding models trained on the course's Kaggle dataset, comparing Softmax, Triplet (batch-hard) and ArcFace losses with cosine and Euclidean matching (Section 4.1);
2. a liveness model fine-tuned on a CelebA-Spoof subset and our own phone-replay recordings (Section 4.2);
3. an emotion classifier fine-tuned on FER-2013 (Section 4.3);
4. a desktop application that runs all models at 33 FPS on a laptop CPU and logs attendance only after a face has been live and consistently identified over several frames (Sections 2, 3.5, 4.4).

Every model was trained or fine-tuned by the team; ImageNet weights were used only as a starting point.

---

## 2. System Framework
<!-- Kiên · budget 380 words -->

[**Figure 1.** Pipeline: webcam 640×480 → detection and alignment (MediaPipe, 112×112 RGB) → liveness (MobileNetV3-Small) → SPOOF: red box, stop · REAL: recognition (ResNet-18, 512-d) → emotion (ResNet-18, 7 classes) → per-track attendance decision → GUI and SQLite. TODO (Kiên): draw with `plot_style` colours.]

The order of the stages is a design decision:

| Stage | Position | Why |
|---|---|---|
| Detection + alignment | first | Every model was trained on aligned crops; the box is enlarged by 60 % per side so run-time crops match training crops. |
| **Liveness** | **before recognition** | A spoof is stopped before it can be identified, so a photo can never produce a check-in, and rejected faces skip the two heavier models. |
| Recognition | after liveness | L2-normalised 512-d embedding matched against registered employees by cosine similarity. |
| **Emotion** | **after recognition** | The emotion is attached to a known employee (per-person `emotion_log`), and no emotion is ever reported for a photo. |

**Module interfaces.** The four modules were built in parallel against one set of abstract interfaces (`common/interfaces.py`): every model receives the same 112×112 RGB crop and returns a fixed result type (liveness: P(real); recognition: a 512-d vector; emotion: 7 probabilities). Each module could be replaced by a dummy until its weights existed, so the application was tested end to end from week 1. A model loader falls back to the dummy with a red on-screen warning, so a demo can never run on a dummy unnoticed.

**Open-set matching.** An identity is accepted only if (1) its cosine score is at least the threshold, 0.335 (FPR = 1 % on `verification_pairs_val` for the deployed triplet_v4_mask model) [TODO: final value after the webcam test, #22]; (2) the person's score, the mean of their two best registration samples, beats the second-best person by 0.05; and (3) the crop is sharp and confidently detected, otherwise it is shown as "Face unclear" instead of guessed.

**Registration.** A live face that matches nobody for 2 s triggers a registration banner. The app captures 8 samples over about 3 s (each REAL, detector score ≥ 0.8, sharp), warns if they already match an existing employee, and stores only the embeddings.

---

## 3. Methodology

### 3.1 Datasets and Preprocessing
<!-- Hưng (with data from Hùng and Hiếu) · budget 300 words · see docs/05 for the required content -->

[TODO (Hưng): write this section. Required: Table 1 below; one paragraph per dataset (source and licence, size, splits, how the 112×112 / 64×64 / 48×48 inputs are produced); the person-wise split for self-collected data; augmentation summary pointing to Table 2; consent for self-recorded faces.]

**Table 1. Datasets.**

| Module | Dataset | Train | Validation / test | Input |
|---|---|---|---|---|
| Recognition | Course Kaggle face set: 4,000 identities | 380,638 images (15–249 per identity) | `verification_pairs_val`: 8,805 labelled pairs (4,315 same / 4,490 different) | 64×64 RGB |
| Liveness | CelebA-Spoof subset (2,000 / 300 / 400 subjects) | 14,919 live / 15,952 spoof | 2,215 / 2,400 val; 1,946 / 1,931 test | 112×112 RGB |
| Liveness | Self-collected webcam video, 4 members | 3 members: 2,183 live / 1,005 spoof (phone replay) | NTK held out: 297 live / 170 spoof | 112×112 RGB |
| Emotion | FER-2013, 7 classes | 28,709 (happy 25.1 %, disgust 1.5 %) | test: 7,178 | 48×48 grey |

**Table 2. Training settings.** All backbones start from ImageNet weights except mini-Xception (from scratch); all layers are fine-tuned.

| Model | Input | Loss | Optimiser, learning rate | Batch | Epochs | Augmentation |
|---|---|---|---|---|---|---|
| Softmax (ResNet-18) | 64×64 | Cross-entropy, 4,000 classes | SGD 0.1 | 256 | 25 | flip, crop, colour jitter |
| Triplet v4 (ResNet-18) | 64×64 | Triplet, batch-hard, margin 0.2 | Adam 5×10⁻⁵ | 128 (P = 32 × K = 4) | 10 | flip, crop, colour jitter |
| ArcFace (ResNet-18) | 64×64 | ArcFace, s = 30, m = 0.5 | SGD 0.02 | 256 | 15 | flip, crop, colour jitter |
| Triplet v4 + mask (deployed) | 64×64 | Triplet, margin 0.2 | [TODO: Hùng] | [TODO] | [TODO] | + synthetic mask, p = 0.5 |
| Liveness (MobileNetV3-Small) | 112×112 | Cross-entropy | AdamW 3×10⁻⁴, wd 10⁻², cosine | 64 | 12 × 16,000 images | zoom crop 0.45–1, flip, colour jitter, light blur, JPEG |
| Emotion mini-Xception | 48×48 grey | Weighted cross-entropy | Adam 10⁻³ | 64 | 60 | crop, flip, rotation ±10°, erasing |
| Emotion ResNet-18 | 96×96 | Weighted CE, label smoothing 0.1 | AdamW 10⁻⁴ backbone / 10⁻³ head, cosine | 128 | 30 | crop, flip, rotation ±10°, jitter, erasing |

### 3.2 Face Detection and Verification
<!-- Hùng · budget 650 words · see docs/05 for the required content -->

[TODO (Hùng): write this section. Required: detector and alignment (MediaPipe, eye-line rotation, 60 % margin, why the margin matches the dataset crops); ResNet-18 backbone adapted to 64×64 (max-pool removed), 512-d L2-normalised embedding; the three losses with one equation each (Softmax, Triplet with batch-hard mining and P×K sampling, ArcFace), what each one optimises and why it should help verification; cosine vs Euclidean on normalised embeddings (why they rank identically); how the threshold is chosen (FPR = 1 % on the validation pairs) and why FPR rather than EER for attendance; the masked fine-tune (innovation, #16 A) in two sentences; per-sample matching (top-k = 2, margin).]

### 3.3 Liveness Detection
<!-- Hiếu · budget 420 words -->

**Task and metrics.** Liveness is a binary decision per face: live or spoof. We report the ISO/IEC 30107-3 metrics (ISO/IEC, 2017): **APCER**, the share of attacks accepted as live (the security error); **BPCER**, the share of live faces rejected (the usability error); **ACER**, their mean; and AUC. They are reported separately because their costs differ: a high APCER lets a photo check someone in, a high BPCER makes an employee wait.

**Data and split.** We combine a CelebA-Spoof subset (Zhang et al., 2020), which covers print, poster and screen attacks from many devices, with our own webcam recordings: each member recorded 5–6 live clips (three lighting levels, two distances) and two phone-replay clips (Table 1). Every 5th frame is cropped with the application's own detector and margin, so training crops match run-time crops. Neighbouring frames are near-copies, so we split **by person**: three members train and NTK is held out.

**Model and training.** MobileNetV3-Small (Howard et al., 2019) with a 2-class head, 1.5 M parameters, all layers fine-tuned on the 112×112 crop (9.8 ms per face, Section 4.4). Table 2 lists the settings; two choices matter most:

- **Balanced mixing.** The public set is ten times larger than ours, so each epoch draws 16,000 images, 60 % from CelebA-Spoof and 40 % from our recordings, with live and spoof equally likely in each.
- **Anti-shortcut augmentation.** A random zoom (scale 0.45–1.0) removes the phone bezel and fingers from many spoof crops; otherwise the model can learn "there is a phone" instead of "this is not skin" (Section 4.2). Blur is kept weak because it would erase moiré and print texture.

The epoch with the lowest mean HTER over the CelebA-Spoof validation set and NTK is kept, so the model is not tuned to one domain.

**Run-time decision.** P(live) is averaged over the last 10 frames of the same tracked face and compared with 0.5. Attendance additionally needs 8 consecutive REAL frames (Section 3.5), so an attack must fool the smoothed score for a quarter of a second, not one frame.

### 3.4 Emotion Recognition
<!-- Hưng · budget 400 words · see docs/05 for the required content -->

[TODO (Hưng): write this section. Required: the two models (mini-Xception from scratch, ~57 k parameters; ResNet-18 fine-tuned, input 96×96, layer-wise learning rates) and why both; class imbalance (disgust 1.5 % of training data): weighted cross-entropy and macro-F1 as the selection metric; label smoothing; run-time path: crop to grey, resize, every 3rd frame, EMA smoothing per track (α = 0.5, the value in config.yaml) and the neutral gate (0.12) with a one-line justification each.]

### 3.5 UI and Integration
<!-- Kiên · budget 300 words -->

**Threads.** A PyQt5 `VideoThread` reads the webcam at 640×480, runs the whole pipeline and sends the frame, per-face results and FPS to the GUI thread, which only draws. No model runs on the GUI thread, so the window stays responsive. A failed frame is skipped instead of stopping the video, a dropped camera is reopened, and an error in any button handler is logged rather than closing the application.

**Display.** Each face gets a box and caption: green for an identified live employee, yellow for an unknown live person, red for a spoof. The side panel shows name, ID and match score, a REAL/SPOOF badge with the liveness score, the emotion icon, the check-in time and today's list (Figure 2).

[**Figure 2.** Main window with real models: an identified employee and a phone-screen spoof. TODO (Kiên): screenshot.]

**Attendance logic.** An IoU tracker gives each face an ID that persists across frames, and all temporal state is kept per track. A check-in is written only when the same track (1) is REAL for 8 consecutive frames, (2) wins at least 5 of the last 8 identity votes, and (3) has no check-in in the last 30 minutes, checked against the database so a restart cannot log anyone twice. The label on screen is the vote winner, so names do not flicker and one lucky frame of a stranger never turns the box green.

**Storage.** SQLite holds the employees' embeddings (reloaded at start-up, tagged with the recognition model that produced them), check-ins with their match and liveness scores, the emotion log (at most one row per employee every 10 s) and security events: a stranger who stays unmatched for 3 s or a face that stays SPOOF for 1.5 s raises an alert with a snapshot.

---

## 4. Results and Discussion

### 4.1 Face Verification
<!-- Hùng · budget 280 words · see docs/05 for the required content -->

**Table 3. Verification on `verification_pairs_val` (8,805 pairs).** Source: `results/tables/TV1/recognition_auc.csv`.

| Model | Metric | AUC | EER | TPR at FPR = 1 % |
|---|---|---|---|---|
| Softmax | cosine / Euclidean | 0.9507 | 0.108 | 0.583 |
| Triplet v4 | cosine / Euclidean | **0.9648** | **0.091** | 0.589 |
| ArcFace | cosine / Euclidean | 0.9336 | 0.139 | 0.574 |
| Triplet v4 + mask (deployed) | cosine | 0.9630 | [TODO: Hùng] | **0.600** |

[**Figure 3.** ROC curves of the three losses (cosine) with the FPR = 1 % line. TODO (Hùng): regenerate `roc_recognition.png` with Triplet v4 instead of v3 (and add v4 + mask).]

[TODO (Hùng): write the discussion. Required: why Triplet wins and ArcFace loses here (explain, do not just state); why cosine and Euclidean give identical AUC on L2-normalised embeddings and what unnormalised Euclidean does (`euclidean_raw` rows); what the masked fine-tune costs on normal faces and gains on masked faces (#16 A numbers); webcam result from #22 (correct, wrong-person and unknown-accepted rates) and the final threshold.]

### 4.2 Liveness
<!-- Hiếu · budget 280 words -->

**Protocol.** Each model is tested on data it never saw: held-out NTK (149 live / 85 spoof frames) and the CelebA-Spoof test subset (973 / 966 images, 400 unseen subjects). A **bezel-free** test cuts every crop to its central 60 %, removing the phone frame: a model that is right on the full crop but wrong here has learnt the phone, not the face.

**Table 4. Liveness on held-out data (threshold 0.5).** Source: `results/tables/liveness_eval.csv`.

| Model | Training data | NTK APCER | NTK BPCER | NTK ACER | NTK ACER, bezel-free | CelebA-Spoof ACER | CelebA-Spoof AUC |
|---|---|---|---|---|---|---|---|
| A | CelebA-Spoof only | 0.118 | 0.054 | 0.086 | 0.101 | **0.150** | **0.943** |
| B | 3 team members only | **0.012** | **0.000** | **0.006** | 0.321 | 0.465 | 0.556 |
| **C (deployed)** | both | 0.024 | **0.000** | 0.012 | **0.010** | 0.162 | **0.943** |

[TODO (Hiếu): confirm that A saw no self-collected data, and that B was trained on BTH, NHH and TNH at 224 px.]

**Domain gap (A).** Public data alone ranks attacks well on CelebA-Spoof but lets through 11.8 % of NTK's phone replays and rejects 27 % of BTH's live frames.

**Shortcut learning (B).** Our data alone looks perfect on NTK, but APCER jumps from 0.012 to 0.635 once the bezel is removed, and B is near chance on CelebA-Spoof (AUC 0.556): it recognises the phone. This motivated the zoom augmentation and the mixed data.

**Selected model (C).** Only the combined model works on both domains: ACER 0.012 on NTK, 0.010 without the bezel, and the same AUC as A on CelebA-Spoof.

**Limitations.** Our recordings contain phone replays only; print and other screen attacks appear only in CelebA-Spoof, where C still accepts 29 % of attack frames (frame level, before smoothing). NTK is a single person, so its figures are indicative. The threshold was not tuned for a target APCER, and we compared training data rather than architectures. [TODO (Hiếu): one sentence with the webcam phone-replay result (N attempts, how many labelled SPOOF, any check-in), or delete.]

### 4.3 Emotion
<!-- Hưng · budget 250 words -->

**Table 5. FER-2013 test set (7,178 images).** Source: `results/tables/emotion_results.csv`.

| Model | Parameters | Accuracy | Macro-F1 | Disgust recall | CPU ms/face |
|---|---|---|---|---|---|
| mini-Xception | 57 k | 59.91 % | 0.563 | **72.1 %** | **2.7** |
| **ResNet-18 (deployed)** | 11.2 M | **66.69 %** | **0.636** | 70.3 % | 14.4 |

ResNet-18 improves accuracy by 6.8 points and macro-F1 by 0.073, in line with reported human accuracy on FER-2013 of about 65 % (Goodfellow et al., 2013). It is five times slower, but running it on every third frame keeps the pipeline above 30 FPS (Section 4.4), so we deploy it. Every class gains F1; the largest gains are on the hardest classes, fear (+0.139) and sad (+0.081).

[**Figure 4.** Row-normalised confusion matrix of ResNet-18 (`results/figures/emotion_confusion_resnet18.png`).]

Three confusions remain (Figure 4): disgust → angry (18.0 %), fear → sad (21.9 %) and neutral → sad (17.0 %). Disgust and anger share facial action units such as the brow lowerer and nose wrinkler (Ekman & Friesen, 1978), and disgust has only 436 training images; at 48×48 a slight lip depression in sadness resembles the mouth stretch of mild fear.

On the webcam, happy and surprise are recognised reliably, while raw labels flicker between neutral, sad and angry during speech. Per-track EMA smoothing (α = 0.5) and the neutral gate reduce label switches from about 2.1 to under 0.4 per second. [TODO (Hưng): confirm these figures were measured with α = 0.5, the value in config.yaml, or re-measure.]

### 4.4 System Performance
<!-- Kiên · budget 110 words -->

**Table 6. Pipeline latency on the demo laptop** (Intel Core i5-12450HX, CPU only, live webcam; 600 frames with one face, 300 with two). Source: `results/tables/system_performance.csv`.

| Stage | 1 face, mean ms | 1 face, p95 | 2 faces, mean ms | 2 faces, p95 |
|---|---|---|---|---|
| Detection | 3.0 | 4.1 | 3.9 | 6.1 |
| Liveness | 9.8 | 15.1 | 22.0 | 34.4 |
| Recognition | 13.2 | 20.9 | 37.1 | 85.0 |
| Emotion (every 3rd frame) | 3.8 | 15.4 | 10.7 | 56.0 |
| **Total / FPS** | **29.9 / 33 FPS** | 50.4 | **73.7 / 14 FPS** | 160.0 |

Recognition and liveness dominate because they run on every face in every frame. Both configurations exceed the 10 FPS target; the two-face p95 comes from frames where emotion runs for both faces. FPS excludes capture and drawing.

**System test.** [TODO (Hưng, Kiên): results of the 10 cases in `docs/SYSTEM_TEST_PLAN.md`, one sentence: "X/10 passed; TC.. failed because ...".]

### 4.5 Limitations and Ethics
<!-- Hưng · budget 230 words -->

**Domain gap.** All three models were trained on public images that differ from our webcam: 64×64 web photos for recognition, a public spoof set for liveness and posed 48×48 apex expressions for emotion. Webcam frames are noisier, often low-light and mostly show transitional or neutral expressions. Our tests used four team members of similar age and background, so error rates for other groups are unknown.

**Attack coverage.** Self-recorded attacks are phone replays only (Section 4.2); 3D masks and high-quality video replays are not addressed.

**Privacy.** Employees are stored as embeddings, never as face images. However, security alerts save a snapshot of each unknown visitor and spoof attempt, and check-ins and emotions are logged per employee; a deployment would need consent, access control and a retention limit, which the prototype does not enforce.

**Emotion at work.** Facial expressions are not a reliable readout of inner states (Barrett et al., 2019), so the system labels expressions, not feelings. The EU AI Act prohibits emotion recognition in the workplace except for medical or safety reasons (Regulation (EU) 2024/1689, Art. 5(1)(f)); in SmartAttend it is a course demonstrator and would require a legal basis and opt-in consent before any real use.

---

## 5. Conclusion and Future Work
<!-- Kiên · budget 130 words -->

SmartAttend shows that a complete attendance system can be built from models a small team trains itself and still run in real time on a laptop CPU. Triplet loss gave the best verification AUC (0.9648, against 0.9507 for Softmax and 0.9336 for ArcFace) and kept 0.9630 after the masked fine-tune used in the app; ResNet-18 reached 66.69 % on FER-2013; and the liveness model reached an ACER of 1.2 % on a held-out member and 16.2 % on CelebA-Spoof. The pipeline runs at 33 FPS with one face. Placing liveness first and requiring consecutive live frames and a majority identity vote turns imperfect models into a check-in that one frame cannot fool. Future work: more webcam data to tune thresholds, printed and screen attacks in our own data, and challenge-response liveness against video replay.

---

## References
<!-- APA 7. Each author verifies the entries they cite (authors, year, venue, pages) and adds missing ones. Remove any entry not cited in the text. -->

Arriaga, O., Valdenegro-Toro, M., & Plöger, P. (2017). *Real-time convolutional neural networks for emotion and gender classification* (arXiv:1710.07557). arXiv.

Barrett, L. F., Adolphs, R., Marsella, S., Martinez, A. M., & Pollak, S. D. (2019). Emotional expressions reconsidered: Challenges to inferring emotion from human facial movements. *Psychological Science in the Public Interest, 20*(1), 1–68.

Bazarevsky, V., Kartynnik, Y., Vakunov, A., Raveendran, K., & Grundmann, M. (2019). *BlazeFace: Sub-millisecond neural face detection on mobile GPUs* (arXiv:1907.05047). arXiv.

Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). ArcFace: Additive angular margin loss for deep face recognition. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 4690–4699).

Ekman, P., & Friesen, W. V. (1978). *Facial action coding system*. Consulting Psychologists Press.

Goodfellow, I. J., et al. (2013). Challenges in representation learning: A report on three machine learning contests. In *Neural Information Processing (ICONIP 2013)* (pp. 117–124). Springer.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778).

Hermans, A., Beyer, L., & Leibe, B. (2017). *In defense of the triplet loss for person re-identification* (arXiv:1703.07737). arXiv.

Howard, A., et al. (2019). Searching for MobileNetV3. In *Proceedings of the IEEE/CVF International Conference on Computer Vision* (pp. 1314–1324).

ISO/IEC. (2017). *Information technology — Biometric presentation attack detection — Part 3: Testing and reporting* (ISO/IEC Standard No. 30107-3:2017).

Regulation (EU) 2024/1689 of the European Parliament and of the Council laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). (2024). *Official Journal of the European Union*.

Schroff, F., Kalenichenko, D., & Philbin, J. (2015). FaceNet: A unified embedding for face recognition and clustering. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 815–823).

Zhang, Y., et al. (2020). CelebA-Spoof: Large-scale face anti-spoofing dataset with rich annotations. In *Computer Vision – ECCV 2020* (pp. 70–85). Springer.
