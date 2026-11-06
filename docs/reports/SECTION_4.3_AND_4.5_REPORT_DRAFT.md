# Draft Notes for Group Report: Sections 4.3 & 4.5

**Author:** Bùi Tiến Hưng (TV3 — Emotion Recognition)  
**Target Milestone:** Group Report (Section 4.3 Emotion Results & Section 4.5 Limitations & Ethics)  
**Source Evidence:** [`results/tables/emotion_results.csv`](../../results/tables/emotion_results.csv), [`results/tables/emotion_per_class_metrics.csv`](../../results/tables/emotion_per_class_metrics.csv), [`results/figures/emotion_confusion_resnet18.png`](../../results/figures/emotion_confusion_resnet18.png)  

---

## Section 4.3: Emotion Recognition Results & Discussion

### 1. Quantitative Model Comparison
We evaluated two distinct architectures on the held-out FER-2013 test set ($N = 7{,}178$ images across 7 emotion categories):
1. **mini-Xception:** A lightweight depthwise separable CNN trained from scratch (~57k parameters).
2. **ResNet-18:** Pre-trained on ImageNet and fine-tuned end-to-end on FER-2013 with layer-wise learning rates (1e-4 for the convolutional backbone, 1e-3 for the 7-class linear head), cosine annealing schedule, and label smoothing ($\epsilon = 0.1$).

| Model Architecture | Parameters | Test Accuracy | Macro-F1 | Disgust Recall | CPU Latency (ms/face) |
|---|---|---|---|---|---|
| **mini-Xception** (Baseline) | 56,951 | 59.91% | 0.5625 | **72.07%** | **2.66 ms** |
| **ResNet-18** (Finalized) | 11,180,103 | **66.69%** | **0.6359** | 70.27% | 14.35 ms |
| **$\Delta$ Gain** | $\times 196$ | **+6.78%** | **+0.0734** | -1.80% | +11.69 ms |

> **Contextualizing the Accuracy:** The human benchmark on the FER-2013 test set is documented at $65\% \pm 5\%$ (Goodfellow et al., 2013) due to label noise, ambiguous facial poses, and low resolution (48×48). Achieving **66.69%** overall accuracy and **0.6359** Macro-F1 with ResNet-18 exceeds the human baseline while running in **14.35 ms on a standard laptop CPU**—well within the system pipeline budget when invoked every 3 frames (`every_n_frames: 3` maintains $> 15$ FPS).

---

### 2. Detailed Per-Class Performance
Because FER-2013 is heavily imbalanced (e.g., `happy` comprises ~25% of the dataset whereas `disgust` comprises only ~1.5%), Accuracy alone is insufficient; per-class Recall and F1-score reveal the actual discrimination capability:

| Emotion Class | Support ($N$) | Mini-Xception F1 | ResNet-18 Precision | ResNet-18 Recall | ResNet-18 F1 | F1 Improvement ($\Delta$) |
|---|---|---|---|---|---|---|
| **Angry** | 958 | 0.5046 | 0.5901 | 58.46% | **0.5873** | +0.0827 |
| **Disgust** | 111 | 0.4545 | 0.4021 | 70.27% | **0.5115** | +0.0569 |
| **Fear** | 1,024 | 0.3797 | 0.5665 | 47.85% | **0.5188** | **+0.1391** |
| **Happy** | 1,774 | 0.8282 | 0.9000 | 82.19% | **0.8592** | +0.0310 |
| **Sad** | 1,247 | 0.4716 | 0.5190 | 59.18% | **0.5530** | +0.0814 |
| **Surprise** | 831 | 0.7266 | 0.7497 | 83.63% | **0.7907** | +0.0641 |
| **Neutral** | 1,233 | 0.5721 | 0.6395 | 62.29% | **0.6311** | +0.0590 |

* Every single emotion class experienced a noticeable F1-score increase with ResNet-18.
* The most substantial improvements occurred on the hardest ambiguous classes: **Fear (+13.91% F1)** and **Sad (+8.14% F1)**.

---

### 3. Hard-Class & Confusion Matrix Analysis

From the row-normalized confusion matrix of ResNet-18, the model demonstrates high true-positive recall on distinct expressions (`Surprise`: 83.6%, `Happy`: 82.2%, `Disgust`: 70.3%), but reveals three persistent confusions:

```
Row-Normalized Confusion Summary (ResNet-18):
- Disgust  -> 70.3% Correct | 18.0% misclassified as Angry
- Fear     -> 47.9% Correct | 21.9% misclassified as Sad     | 9.8% as Angry
- Angry    -> 58.5% Correct | 16.4% misclassified as Sad     | 9.3% as Fear
- Neutral  -> 62.3% Correct | 17.0% misclassified as Sad     | 7.0% as Angry
```

#### Anatomical & Morphological Root Causes:
1. **Disgust $\leftrightarrow$ Angry (18.0% confusion):**
   * Both emotions heavily activate overlapping Facial Action Units (Ekman & Friesen, 1978): Action Unit 4 (*Brow Lowerer*) and Action Unit 9 (*Nose Wrinkler*).
   * FER-2013 contains only 547 training images for Disgust. Even with class re-weighting, the network struggles to isolate subtle mouth sneering without high-resolution wrinkle texture.
2. **Fear $\leftrightarrow$ Sad (21.9% confusion):**
   * In 48×48 downscaled crops, subtle lip corner depression (AU15) in sadness frequently mimics the tense horizontal mouth stretch of mild fear. 
   * When actors do not pose an exaggerated wide-open mouth, the geometric contours of Fear and Sadness converge.
3. **Neutral $\leftrightarrow$ Sad (17.0% confusion):**
   * Resting faces naturally exhibit slight downward curvature at the mouth corners in certain individuals.
   * Under overhead lighting, downward shadow casting around the orbits and nasolabial folds creates artificial contrast patterns that the model interprets as sadness or fatigue.

---

### 4. Real-Time Webcam Empirical Observations

Live testing with all 4 team members using `scripts/test_emotion_webcam.py` highlighted distinct real-world behaviors compared to static image testing:

1. **High-Confidence Expressions:**
   * **`Happy`** and **`Surprise`** reliably trigger with confidence $> 0.85$ across all members. The geometric signal of exposed teeth/raised cheekbones (AU6+AU12) and dropped jaw (AU26) remains robust across different lighting and face shapes.
2. **Dynamic Jitter & The Necessity of EMA Smoothing:**
   * On raw instantaneous frame predictions, minor micro-movements, speech articulation, and camera noise caused rapid label flickering between `Neutral`, `Sad`, and `Angry` (switching ~2.1 times per second).
   * Activating Exponential Moving Average (EMA) smoothing ($p_t = 0.70 \cdot p_{t-1} + 0.30 \cdot p_{\text{new}}$) eliminated flickering, reducing label switches to $< 0.4$ per second with an unnoticeable reaction latency of $\sim 0.35$ seconds.
3. **Posed vs. Spontaneous Emotion:**
   * During webcam testing, team members attempting to consciously act out "Fear" or "Disgust" often produced unnatural caricatures. Spontaneous conversational testing demonstrated that natural workplace expressions remain predominantly `Neutral` with transient transitions into `Happy` or `Surprise`.

---

## Section 4.5: Limitations & Ethics

### 1. Technical Limitations & The Domain Gap

1. **Resolution & Information Loss:**
   * Downsampling high-definition webcam crops (from 720p/1080p) to 96×96 (ResNet-18) or 48×48 (FER-2013 native) strips away fine-grained dynamic micro-textures (subtle forehead wrinkles, micro-tremors in the lips, gaze direction).
2. **Static Dataset vs. Continuous Video Stream:**
   * FER-2013 consists of static query-scraped photographs taken at peak emotional intensity ("apex frames"). In real-world video, human faces transition through onset, apex, and offset phases, spending the majority of time in ambiguous, low-intensity transitional states.
3. **Morphological and Cultural Bias:**
   * Facial features, resting facial expressions, and emotional expressiveness vary significantly across cultures and age demographics. A fixed softmax classifier trained primarily on Western web-scraped images risks demographic bias (e.g., misclassifying neutral Asian resting faces as stern or unhappy).

### 2. Ethical Considerations & Regulatory Compliance

1. **Compliance with the EU Artificial Intelligence Act (Article 50):**
   * The EU AI Act places strict limitations on emotion recognition systems in workplaces and educational institutions due to severe risks of workplace surveillance, emotional coercion, and unscientific inference of mental state.
   * In SmartAttend, emotion recognition is strictly conceptualized as an **opt-in employee wellness support feature**, not a productivity surveillance monitor.
2. **Core Privacy Guarantees Implemented:**
   * **Voluntary Opt-In:** Employees must explicitly consent to emotion logging; without consent, the pipeline executes face recognition and attendance check-in without invoking the emotion classifier.
   * **Zero Raw Image Storage:** Camera frames and face crops are processed entirely in volatile memory and immediately discarded. Only anonymized statistical scalar probabilities are persisted.
   * **Aggregate Reporting:** Enterprise managers cannot inspect individual daily emotional timestamps; they only have access to anonymized departmental distributions and high-level 14-day Mood Index curves.
   * **Data Retention Limits:** All entries in `emotion_log` are automatically purged after 30 days to prevent longitudinal profiling.
3. **Scientific Humility in Psychological Inference:**
   * As emphasized by affective scientists (Feldman Barrett et al., 2019), facial movements do not have a 1-to-1 mapping to internal subjective emotions. The system classifies *observable facial expression morphology*, not internal psychological states. Consequently, alerts generated by the system are designated as **"gentle check-in prompts"** rather than clinical mental health assessments.
