# Draft for the Group Report: Sections 3.3 & 4.2

**Owner:** Nguyễn Hữu Hiếu (TV2 — Liveness Detection) · **Issue:** #67 · **Final due:** Tue 24 Nov
**Page budget:** 3.3 ≈ 1.25 pages, 4.2 ≈ 0.75 page
**Source evidence:** [`liveness/train.py`](../../liveness/train.py), [`liveness/evaluate.py`](../../liveness/evaluate.py), [`results/tables/liveness_experiments.csv`](../../results/tables/liveness_experiments.csv), [`results/tables/liveness_eval.csv`](../../results/tables/liveness_eval.csv), [`checkpoints/train_v2.log`](../../checkpoints/train_v2.log), [`results/tables/system_performance.csv`](../../results/tables/system_performance.csv)

> **Scope.** Our own recordings contain **phone-replay attacks only** (a face shown on a smartphone screen). Printed-photo and other screen attacks are covered only through the public CelebA-Spoof data. The text below says this explicitly and does not claim webcam results for print or screen attacks.
>
> Items marked **TODO** need data or a confirmation from Hiếu before the final version.

---

## 3.3 Liveness Detection

**Task and metrics.** Liveness detection is a binary decision for each detected face: *live* (a real person in front of the camera) or *spoof* (a presentation attack). We report the ISO/IEC 30107-3 presentation-attack metrics [ref]:

- **APCER** (Attack Presentation Classification Error Rate): the fraction of spoof faces accepted as live. This is the security error.
- **BPCER** (Bona-fide Presentation Classification Error Rate): the fraction of live faces rejected as spoof. This is the usability error.
- **ACER** = (APCER + BPCER) / 2, plus the threshold-free **AUC**.

APCER and BPCER are reported separately because the two errors have different costs in an attendance system. A high APCER means a photo can check someone in. A high BPCER means an employee has to stand in front of the camera for longer.

**Data.** We combine two sources (Table 1, row "Liveness"):

1. **CelebA-Spoof subset** [ref]. 2,000 subjects for training, 300 for validation and 400 for testing, with no subject in more than one split. After face cropping this gives 14,919 live / 15,952 spoof training images. CelebA-Spoof contains many attack types (printed photos, posters, phone, tablet and PC screens), taken with many capture devices.
2. **Self-collected recordings.** Four team members (BTH, NHH, NTK, TNH) each recorded 5–6 live videos (bright, dim and dark lighting, near and far) and 2 phone-replay videos on the demo laptop's webcam. We kept every 5th frame and cropped it with the **same MediaPipe detector and margin as the live app**, so the training crops look exactly like the crops the model receives at run time. This gives 2,480 live and 1,175 spoof crops.

**Person-wise split.** Consecutive frames of one video are almost identical, so a random frame-level split would put near-copies of the same face in both train and validation and inflate the scores. We split **by person**: BTH, NHH and TNH are used for training (2,183 live / 1,005 spoof) and **NTK is held out** for validation and testing (297 live / 170 spoof).

**Model.** We fine-tune **MobileNetV3-Small** (`mobilenetv3_small_100` from timm, ImageNet initialisation) [ref] with a new 2-class head. The whole network is fine-tuned; this is transfer learning, not a frozen pre-trained model. The input is the 112×112 face crop the app already produces, so no upsampling is needed at run time. With 1.52 M parameters, the model takes **9.8 ms per face on the demo laptop's CPU** (mean over 600 webcam frames, Section 4.4), which leaves room for recognition and emotion in the same frame.

**Training scheme.** Table 1 lists the hyperparameters. The key choices are:

- **Balanced mixing of the two sources.** The public set is about ten times larger than ours, so plain concatenation would drown the self-collected data. Each epoch draws 16,000 images, **60 % from CelebA-Spoof and 40 % from our recordings**, and live and spoof are sampled equally often within each source (`WeightedRandomSampler`). Because the sampler already balances the classes, the cross-entropy loss is unweighted. **TODO (Hiếu): confirm the 0.6 / 0.4 share used for the v2 run; the log only shows 250 batches × 64 = 16,000 images per epoch.**
- **Loss and optimiser.** Cross-entropy, AdamW (lr 3 × 10⁻⁴, weight decay 10⁻²), cosine learning-rate decay, batch size 64, 12 epochs, seed 42. Training took 45.6 min on a laptop CPU.
- **Anti-shortcut augmentation.** `RandomResizedCrop` with scale 0.45–1.0 zooms into the face, so many spoof crops lose the phone bezel and the fingers around the screen. Without this, the model can learn "there is a phone frame" instead of "this surface is not skin" (Section 4.2 shows this happened to our first model). We also use horizontal flips, colour jitter (brightness and contrast ±0.3), light Gaussian blur (σ ≤ 0.8, p = 0.2) and random JPEG re-compression (quality 40–95, p = 0.3). Blur is kept weak on purpose, because strong blur would erase the moiré and print texture that separate a screen from skin.
- **Model selection.** After every epoch, we compute APCER and BPCER separately on the CelebA-Spoof validation set and on NTK, and keep the epoch with the lowest **mean HTER** over the two. This avoids choosing a model that is good on one domain only. The best epoch was 11 (CelebA-Spoof val HTER 0.053, NTK HTER 0.013).

**Run-time decision.** The model outputs P(live) for every face in every frame. In the pipeline (Section 3.5), this score is **averaged over the last 10 frames of the same tracked face**, and the face is labelled REAL when the average is ≥ 0.5. Smoothing is done per track, so two people in front of the camera never mix their scores. Attendance is logged only after **8 consecutive REAL frames**, so a spoof has to fool the smoothed score for 8 frames in a row (about 0.25 s at the measured 33 FPS), not in a single frame.

**Table 1 (liveness row).** MobileNetV3-Small · 112×112 · cross-entropy · AdamW lr 3e-4, wd 1e-2 · cosine · batch 64 · 12 epochs · 16,000 images/epoch (60 % CelebA-Spoof / 40 % self) · crop scale 0.45–1.0 · threshold 0.5 · smoothing window 10.

---

## 4.2 Liveness Results

**Evaluation protocol.** Every model is tested on two sets it has not seen in training: the held-out person **NTK** (149 live / 85 spoof frames, every 2nd crop) and the **CelebA-Spoof test set** (973 live / 966 spoof, every 2nd image, 400 unseen subjects). We also run a **bezel-free test**: each crop is cut to its central 60 % and resized back, which removes the phone frame and fingers. A model that is correct on the full crop but wrong on the central crop has learnt the phone, not the face. Threshold 0.5 for all models.

**Table 3: Liveness results on held-out data (threshold 0.5).**

| Model | Training data | NTK APCER | NTK BPCER | NTK ACER | NTK AUC | NTK ACER, bezel-free | CelebA-Spoof ACER | CelebA-Spoof AUC |
|---|---|---|---|---|---|---|---|---|
| A. Public only | CelebA-Spoof | 0.118 | 0.054 | 0.086 | 0.977 | 0.101 | **0.150** | **0.943** |
| B. Self only (v1) | 3 team members | **0.012** | **0.000** | **0.006** | **1.000** | 0.321 | 0.465 | 0.556 |
| **C. Combined (v2, deployed)** | CelebA-Spoof + 3 team members | 0.024 | **0.000** | 0.012 | 0.996 | **0.010** | 0.162 | **0.943** |

**TODO (Hiếu): confirm that model A saw no self-collected data and record how model B was trained (its checkpoint has no metadata and uses 224×224 input).** The evaluation table treats A as never having seen any team member and B as trained on BTH, NHH and TNH.

**Model A: the domain gap.** The model trained only on public data ranks spoofs well on CelebA-Spoof (AUC 0.943), but on our webcam it lets through 11.8 % of NTK's phone-replay frames. Because A never saw any of us, all four people are a fair test for it. Its ACER ranges from 0.029 (NHH) to 0.183 (BTH), where 27 % of BTH's live frames are rejected. Public data alone does not transfer to our camera, lighting and phone.

**Model B: shortcut learning.** The model trained only on our recordings looks perfect on NTK (ACER 0.006). The bezel-free test shows why: once the phone frame is cropped out, its APCER on NTK jumps from 0.012 to **0.635**. It recognises *the phone*, not the spoof. It also fails on CelebA-Spoof (AUC 0.556, close to chance) and accepts 87 % of the public attacks. This result is the reason we added the zoom-in augmentation and the public data.

**Model C: selected.** The combined model is the only one that works on both domains. On NTK it keeps ACER at 0.012 on the full crop and **0.010 without the bezel**, so it no longer relies on the phone frame. On CelebA-Spoof it matches the public-only model (AUC 0.943). We deploy C because it removes the weakness of each single-source model at almost no cost on either test set.

**Live webcam check (phone replay).** **TODO (Hiếu): fill in from the webcam test, or delete this paragraph.** On the demo laptop, we held a phone showing a team member's face in front of the camera N times under room lighting. X / N attempts were labelled SPOOF and none / Y was checked in. [**Figure 6**: examples of correct and failed spoof decisions with their P(live) scores. TODO: export from `data/processed/spoof_split/val` or take app screenshots.]

**Limitations.**

- **Attack coverage.** Our own recordings contain phone replays only. Printed photos and laptop/tablet screens appear only in CelebA-Spoof, where model C still accepts **29 % of attack frames** at threshold 0.5 (APCER 0.293). In the app, the 10-frame smoothing and the 8-consecutive-frame rule should make a check-in from such an attack less likely than this frame-level figure suggests, but we did not measure this with a printed photo on the webcam.
- **No per-attack-type breakdown.** Our CelebA-Spoof subset kept only the live/spoof label, not the attack type, so APCER cannot be split into print, poster and screen. Re-exporting the subset with the original CelebA-Spoof labels would allow this.
- **Small held-out set.** The NTK test comes from one person's 6 live and 2 spoof videos, and neighbouring frames are highly correlated. One misclassified spoof frame changes NTK APCER by 1.2 points, so the NTK figures should be read as indicative rather than precise.
- **Untuned threshold.** We used the default 0.5. A threshold chosen on validation data for a target APCER (for example 1 %) would trade some BPCER for security; this was not done.
- **Single architecture.** We compared training data rather than architectures. A from-scratch CNN baseline was planned but not run.

---

### Notes for the editor (not for the report)

- All numbers come from `results/tables/liveness_eval.csv` rows with `held_out=True`, `crop=1.0` unless marked "bezel-free" (`crop=0.6`). Rows with `held_out=False` (persons a model was trained on) are deliberately not used.
- Model names in the CSV: A = `mobilenetv3_best.pth`, B = `mobilenetv3_v1_20261114_002519.pth`, C = `mobilenetv3_20261114_133255.pth` (byte-identical to `weights/liveness/mobilenetv3_v2.pth`, the file the app loads).
- Section 3.1 (datasets) should reuse the data paragraph above; Section 4.5 (limitations) can point to the attack-coverage limitation instead of repeating it.
- References to add: ISO/IEC 30107-3; CelebA-Spoof (Zhang et al., ECCV 2020); MobileNetV3 (Howard et al., ICCV 2019).
