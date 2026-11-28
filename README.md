# SmartAttend

**English** | [Tiếng Việt](README.vi.md)

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [How it works](#how-it-works)
- [Models and results](#models-and-results)
- [Datasets](#datasets)
- [Train and evaluate the models](#train-and-evaluate-the-models)
- [Testing](#testing)
- [Documentation](#documentation)
- [FAQ and troubleshooting](#faq-and-troubleshooting)
- [Known limitations](#known-limitations)
- [Disclaimer](#disclaimer)
- [Team and license](#team-and-license)
- [Attribution](#attribution)
- [References](#references)

## Overview

SmartAttend is a desktop attendance app built for COS30082 Applied Machine Learning. It uses a webcam to recognise registered employees and check whether a face appears live before recording attendance. The PyQt5 app also shows facial expression predictions, flags unknown visitors and suspected spoofs, and exports attendance reports to Excel.

All three models were trained or fine-tuned by the team. Face verification uses a ResNet-18 embedder trained on the course Kaggle face dataset. Liveness detection uses a fine-tuned MobileNetV3-Small, and expression classification uses a ResNet-18 fine-tuned on FER-2013.

## Features

| Area | What the app does |
|---|---|
| Face verification | Matches each live face against registered employees with cosine similarity on 512-dimensional embeddings |
| Registration | Prompts an unknown live person to register, then captures 8 quality-checked photos and checks for duplicates |
| Liveness detection | Labels each tracked face `REAL` or `SPOOF`; a `SPOOF` face is never recognised or checked in |
| Expression recognition | Shows one of seven expressions as an icon and a label, smoothed over time for each face |
| Attendance | Writes a check-in only after 8 consecutive `REAL` frames, 5 of 8 matching identity votes and a 30-minute cooldown |
| Security alerts | Raises an alert with a snapshot for an unknown visitor after 3 s or a spoof attempt after 1.5 s |
| History and reports | Lists check-ins and security events by date, and exports an Excel report with late arrivals and absences |
| Dashboard | Plots expression trends for registered employees |

## Quick start

Use a computer with a webcam and Conda. The project environment uses Python 3.11. The commands below use the CPU build of PyTorch on Windows or Linux. For macOS, NVIDIA GPUs, or a Python virtual environment, see the [setup guide](docs/01_SETUP_MOI_TRUONG.md).

### 1. Set up the environment

```bash
git clone --branch dev https://github.com/KindaRusty/Testing-Facial-Recognition-with-Emotion-and-Liveness.git smartattend
cd smartattend
conda env create -f environment.yml
conda activate smartattend
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/setup_folders.py
python scripts/check_env.py
```

If the environment already exists, start with `conda activate smartattend`. Install PyTorch before the other dependencies so they use the build you selected.

### 2. Add the model weights

The trained checkpoints are too large for git. Download them from the [SmartAttend weights folder on Google Drive](https://drive.google.com/drive/folders/1ZRFYjl9_k5YEGNKOEMyds2jYhN2J3kz7?usp=sharing). Place each file at the path below, which is the path set in [`configs/config.yaml`](configs/config.yaml).

| Model | Path |
|---|---|
| Face recognition | `weights/recognition/triplet_v4_mask_best.pth` |
| Liveness | `weights/liveness/mobilenetv3_v2.pth` |
| Facial expression | `weights/emotion/resnet18_best.pth` |

The repository also contains a [copy of the liveness checkpoint](liveness/mobilenetv3_v2.pth), which you can copy to the liveness path. See the [weights guide](weights/README.md) for naming rules and the training log of each file.

```bash
python scripts/check_models.py --strict
python scripts/check_webcam.py
```

The model check should show `REAL` for all three modules. Close the webcam preview before starting the app.

### 3. Open the app and check in

Launch the app from the repository root.

```bash
python -m smartattend.app.main
```

Click **Register** and follow the capture prompts. After registration, face the webcam until the app records a check-in. Open **History** to find it. The **Dashboard** shows expression trends, and **Export report** creates an Excel workbook.

## Using the app

### Live view

Each detected face gets a coloured box. Green marks a registered employee, yellow marks an unknown live person, and red marks a `SPOOF`. The side panel shows the name, ID, liveness badge and expression icon of the face in front of the camera.

### Register a new employee

When an unknown live face stays in view, the app shows a banner that suggests registration. Click **Register**, enter the full name and employee ID, then click **Start auto capture**. A short countdown lets the person get into position before capture starts.

The app keeps a photo only when the face is live, sharp and facing the camera. It waits about 2 s between photos, so small head turns give more varied samples. After 8 photos it shows them as thumbnails and checks whether the face already matches someone in the gallery. Registrations are saved to the database and reloaded when the app restarts.

### Check-ins

A check-in needs steady evidence, not a single frame. The same tracked face must stay `REAL` for 8 consecutive frames and match the same employee in at least 5 of the last 8 frames. The same employee is not checked in again within 30 minutes, even after a restart.

### Settings

**Settings** changes the recognition threshold while the video keeps running. Raise it if a stranger gets a green box, and lower it if a registered person is often shown as unknown. **Save to config.yaml** keeps the new value for the next start. The default threshold is 0.50.

### History, reports and alerts

**History** lists check-ins and security events for any date range, with the snapshot saved for each alert. **Export report** writes an Excel workbook with three sheets: first check-in per day with a late flag, absences on working days, and security events. The work start time used for the late flag is `app.work_start_time` in the config.

## How it works

![SmartAttend workflow from webcam input through face tracking, liveness, recognition, and expression prediction to local attendance records, history, dashboard, and Excel export](docs/assets/smartattend-workflow.svg)

MediaPipe detects each face, levels the eyes and crops a 112 × 112 RGB image with a 60% margin. The liveness model runs first, and its live probability is averaged over the last 10 frames of the same tracked face. The app skips recognition and expression prediction for faces classified as `SPOOF`.

For a live face, the recognition model produces an L2-normalised embedding. Each employee's score is the mean of their two best sample similarities. A match needs a score of at least 0.50 and a lead of 0.05 over the next person. The expression model runs every third frame and blends each new prediction equally with the previous one.

An intersection-over-union tracker links faces across frames, so each person keeps their own liveness history, identity votes and alert timers. Both suspected spoofs and unknown visitors can trigger security alerts.

## Models and results

All numbers below come from files in [`results/tables/`](results/tables/). The group report explains how each model was trained and why the deployed one was chosen.

### Face verification

Evaluation uses the 8,805 labelled pairs in `verification_pairs_val.txt`. Training runs were selected on separate development pairs built from `val_data`. EER is the equal error rate.

| Model | AUC (cosine) | EER | TPR at FPR = 1% | AUC (Euclidean, raw embeddings) |
|---|---|---|---|---|
| Softmax (classification) | 0.951 | 0.108 | 0.583 | 0.735 |
| Triplet v4 (batch-hard metric learning) | 0.965 | 0.091 | 0.589 | 0.899 |
| ArcFace | 0.934 | 0.139 | 0.574 | 0.678 |
| Triplet v4 + mask fine-tuning (deployed) | 0.963 | 0.096 | 0.600 | 0.881 |

On L2-normalised embeddings, squared Euclidean distance equals 2 − 2 × cosine similarity, so both metrics give the same AUC. Euclidean distance on the raw embeddings is much weaker, which is why the app normalises every embedding. Sources: [`recognition_auc.csv`](results/tables/TV1/recognition_auc.csv) and [`recognition_auc_all_runs.csv`](results/tables/TV1/recognition_auc_all_runs.csv).

### Liveness detection

The deployed model was trained on a CelebA-Spoof subset and recordings of three team members. The fourth member's recordings (NTK) were used for checkpoint selection and evaluation. "Bezel-free" keeps only the central 60% of each crop, which tests whether the model learned the phone frame instead of the face.

| Model | NTK APCER | NTK BPCER | NTK ACER | NTK ACER, bezel-free | CelebA-Spoof ACER | CelebA-Spoof AUC |
|---|---|---|---|---|---|---|
| MobileNetV3-Small v2 (deployed) | 0.024 | 0.000 | 0.012 | 0.010 | 0.162 | 0.943 |

Source: [`liveness_eval.csv`](results/tables/liveness_eval.csv). The file also holds two earlier checkpoints for comparison.

### Expression recognition

| Model | Parameters | Accuracy | Macro-F1 | Disgust recall | CPU ms per face |
|---|---|---|---|---|---|
| mini-Xception | 57 k | 59.91% | 0.563 | 72.1% | 2.7 |
| ResNet-18 (deployed) | 11.2 M | 66.69% | 0.636 | 70.3% | 14.4 |

Both models were evaluated on the 7,178 FER-2013 test images. Sources: [`emotion_results.csv`](results/tables/emotion_results.csv) and the [ResNet-18 confusion matrix](results/figures/fig4_emotion_confusion.png).

### Speed

On an Intel Core i5-12450HX laptop CPU, the full pipeline took 29.9 ms per frame (33 FPS) with one face. With two faces, it took 73.7 ms per frame (14 FPS). These timings exclude camera capture and drawing. Source: [`system_performance.csv`](results/tables/system_performance.csv).

## Datasets

The datasets are not in git, because they are large and contain real faces. Run `python scripts/setup_folders.py` to create the folders, then place each dataset as shown in the [dataset layout](data/README.md).

| Dataset | Used for | Folder |
|---|---|---|
| Course face dataset from Kaggle (4,000 identities) | Training and evaluating face verification | `data/raw/face_kaggle/` |
| CelebA-Spoof subset | Training and evaluating liveness | `data/processed/spoof_celeba/` |
| Team webcam recordings (live faces and phone replays) | Training and evaluating liveness | `data/raw/spoof_selfcollected/` |
| FER-2013 (seven expressions) | Training and evaluating expression recognition | `data/raw/emotion_fer2013/` |

The team recordings show the team members' faces, so they are not shared publicly.

## Train and evaluate the models

You only need this section to reproduce the results. The app itself needs only the checkpoints. Training was run on Google Colab or Kaggle GPUs, and the commands below match the runs that produced the deployed models.

### Face verification

The softmax model starts from ImageNet weights. The triplet and ArcFace models start from the softmax checkpoint, and the deployed model fine-tunes Triplet v4 with synthetic masks.

```bash
# Softmax (classification) baseline
python -m smartattend.recognition.train --loss softmax --run-name softmax --epochs 25 \
    --batch-size 256 --input-size 64 --remove-maxpool

# Development pairs from val_data, used to choose the best epoch
python scripts/make_dev_pairs.py

# Batch-hard triplet loss (Triplet v4)
python -m smartattend.recognition.train --loss triplet --run-name triplet_v4 --epochs 10 \
    --p 32 --k 4 --lr 5e-5 --margin 0.2 --weight-decay 0 --input-size 64 --remove-maxpool \
    --no-pretrained --init-weights weights/recognition/softmax_best.pth \
    --dev-pairs data/processed/dev_pairs_val.txt

# ArcFace (scale 30, margin 0.5, margin warm-up over 3 epochs)
python -m smartattend.recognition.train --loss arcface --run-name arcface_v1 --epochs 15 \
    --batch-size 256 --lr 0.02 --label-smoothing 0 --arc-scale 30 --arc-margin 0.5 \
    --arc-warmup-epochs 3 --input-size 64 --remove-maxpool --no-pretrained \
    --init-weights weights/recognition/softmax_best.pth --dev-pairs data/processed/dev_pairs_val.txt

# Deployed model: Triplet v4 fine-tuned with synthetic masks
python -m smartattend.recognition.train --loss triplet --run-name triplet_v4_mask --epochs 5 \
    --p 32 --k 4 --lr 2e-5 --margin 0.2 --weight-decay 0 --mask-prob 0.5 --input-size 64 \
    --remove-maxpool --no-pretrained --init-weights weights/recognition/triplet_v4_best.pth \
    --dev-pairs data/processed/dev_pairs_val.txt

# ROC, AUC, EER and TPR at FPR = 1% on the labelled pairs
python -m smartattend.recognition.evaluate --weights weights/recognition/triplet_v4_mask_best.pth \
    --at-threshold 0.335 0.50
```

### Liveness detection

```bash
# Face crops from the team videos (every fifth frame)
python liveness/extract_frames.py --raw data/raw --out data/processed/spoof --every 5

# v2 model: 16,000 images per epoch, 60% CelebA-Spoof and 40% team data
python -m liveness.train \
    --train-dirs data/processed/spoof_celeba/train data/processed/spoof_split/train \
    --train-share 0.6 0.4 --epoch-size 16000 \
    --val-dirs data/processed/spoof_celeba/val data/processed/spoof_split/val \
    --epochs 12 --note "v2 celeba+self, crop aug"

# APCER, BPCER, ACER and AUC per person, with and without the bezel
python -m liveness.evaluate weights/liveness/mobilenetv3_v2.pth --held-out NTK
```

### Expression recognition

```bash
python -m smartattend.emotion.train --model mini_xception
python -m smartattend.emotion.train --model resnet18
python -m smartattend.emotion.evaluate --model resnet18 --weights weights/emotion/resnet18_best.pth
```

The emotion scripts use 60 epochs for mini-Xception and 30 for ResNet-18 by default. The notebooks in [`notebooks/`](notebooks/) contain the full training runs with their outputs.

## Testing

Run the unit and GUI tests from the repository root.

```bash
python -m pytest
```

The other checks need the real weights and, for the benchmark, a webcam or a video file.

```bash
python scripts/run_system_test_automated.py            # automated system test cases TC01 to TC10
python scripts/benchmark_pipeline.py --frames 600     # per-stage timing on the webcam
python scripts/check_report_numbers.py                # compares report numbers with result files
```

The manual test cases, such as print and phone attacks in front of the webcam, are described in the [system test plan](docs/SYSTEM_TEST_PLAN.md).

## Documentation

| Topic | Where to look |
|---|---|
| Setup on Windows, macOS, or Linux | [Environment setup guide](docs/01_SETUP_MOI_TRUONG.md) (Vietnamese) |
| Camera, model paths, thresholds, and storage | [App configuration](configs/config.yaml) |
| Automated and manual test procedures | [System test plan](docs/SYSTEM_TEST_PLAN.md) (Vietnamese) |
| Evaluation of the three models | [Recognition results](results/tables/TV1/recognition_auc.csv), [liveness results](results/tables/liveness_eval.csv), [expression results](results/tables/emotion_results.csv), and the [ResNet-18 confusion matrix](results/figures/fig4_emotion_confusion.png) |
| Training data and team notes | [Dataset layout](data/README.md), [notebooks](notebooks/), and [project documents](docs/) |

### Repository layout

| Path | Contents |
|---|---|
| [`src/smartattend/`](src/smartattend/) | Desktop app, detection, recognition, liveness inference, and expression classification |
| [`liveness/`](liveness/) | Liveness data preparation, training, and evaluation tools |
| [`scripts/`](scripts/) | Setup, camera and model checks, and evaluation utilities |
| [`notebooks/`](notebooks/) | Training runs for recognition and expression models, with outputs |
| [`configs/`](configs/) | The shared configuration file read by every module |
| [`tests/`](tests/) | Unit and GUI tests |
| [`weights/`](weights/) | Local model files at the paths the app expects |
| [`app_data/`](app_data/) | Local runtime data, including the attendance database |
| [`results/`](results/) | Evaluation tables and figures |

## FAQ and troubleshooting

### Why does the model check show `DUMMY`?

The app tries to load real models by default. If a checkpoint is missing or fails to load, it warns you and uses a placeholder for that module. Check the paths in `configs/config.yaml`, then rerun `python scripts/check_models.py --strict`.

### What if the webcam does not open?

Close other apps using the camera and check camera permissions. Try `python scripts/check_webcam.py --camera 1`. If it finds the right camera, use `python -m smartattend.app.main --camera 1` to select it in the app.

### Why is a registered person shown as unknown, or a stranger shown as someone else?

The recognition threshold trades missed matches against false matches. Open **Settings** and adjust the threshold while watching the boxes, then save it. Registering again in the usual lighting also helps, because the app compares faces with the registration photos.

### Why did registration stop before 8 photos?

The app accepts only sharp, live, front-facing photos and stops after 30 s. Improve the lighting, face the camera and hold still between photos, then try again.

### Do I need a GPU or training data?

The desktop app can run on a CPU. To run it with real models, you need the trained checkpoints. The datasets are for training and evaluation.

### Where are attendance records stored?

By default, the app writes records to `app_data/smartattend.db` and saves security snapshots under `app_data/unknown/`. See [runtime data](app_data/README.md).

## Known limitations

- Liveness was tested on a small set of webcam recordings in one room. Some phone-screen images still passed as `REAL` under other lighting and angles.
- The deployed recognition threshold of 0.50 reduces false matches but rejects more genuine pairs than the 1% false-positive operating point (0.335).
- Expression labels describe facial movements, not a person's feelings. FER-2013 classes such as fear and sad are often confused.
- Mask robustness was trained with synthetic masks and has not been measured on real face masks.

## Disclaimer

- **Intended use:** SmartAttend is a course project for learning and controlled testing. Use the webcam with people who have agreed to take part.
- **Data collection:** The desktop app processes webcam frames on your computer. The project authors receive no user data automatically from the app.
- **Data stored on your computer:** The default SQLite database, `app_data/smartattend.db`, stores registered names and IDs, face embeddings, attendance records, expression labels, and security events. The app can also save snapshots for security alerts in `app_data/unknown/`. Exported Excel reports may contain personal information.
- **Logging controls:** In [`configs/config.yaml`](configs/config.yaml), set `app.security_snapshot_dir` to `""` to turn off new security snapshots and `app.emotion_log_seconds` to `0` to turn off periodic expression logs. Each check-in still stores an expression label. Limit access to the database, snapshots, and exports, and delete them when you no longer need them.
- **Model limits:** Face matches and liveness decisions can be wrong. Expression labels are estimates based on face images. Review attendance records and security alerts before acting on them.

## Team and license

| Member | Role |
|---|---|
| Nguyễn Thành Kiên | Team lead, pipeline integration, and desktop app |
| Trương Nam Hùng | Face detection and recognition |
| Bùi Tiến Hưng | Facial expression classification and test coordination |
| Nguyễn Hữu Hiếu | Liveness detection and evaluation |

The project code is released under the [MIT License](LICENSE).

## Attribution

The expression icons come from [Twemoji](https://github.com/twitter/twemoji#license) by Twitter, Inc. and other contributors. The graphics are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## References

- Arriaga et al. (2017). [Real-time Convolutional Neural Networks for Emotion and Gender Classification](https://arxiv.org/abs/1710.07557). The mini-Xception expression model.
- Bazarevsky et al. (2019). [BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs](https://arxiv.org/abs/1907.05047). Face detector used through MediaPipe.
- Deng et al. (2019). [ArcFace: Additive Angular Margin Loss for Deep Face Recognition](https://arxiv.org/abs/1801.07698). The ArcFace loss.
- Goodfellow et al. (2013). [Challenges in Representation Learning: A Report on Three Machine Learning Contests](https://arxiv.org/abs/1307.0414). Source for the FER-2013 expression dataset.
- He et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). ResNet-18 backbone for recognition and expression classification.
- Hermans et al. (2017). [In Defense of the Triplet Loss for Person Re-Identification](https://arxiv.org/abs/1703.07737). Batch-hard triplet mining.
- Howard et al. (2019). [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244). MobileNetV3-Small backbone for liveness detection.
- Schroff et al. (2015). [FaceNet: A Unified Embedding for Face Recognition and Clustering](https://arxiv.org/abs/1503.03832). The triplet loss for face embeddings.
- Zhang et al. (2020). [CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations](https://arxiv.org/abs/2007.12342). Public dataset used in liveness experiments.
- ISO/IEC 30107-3:2017. Biometric presentation attack detection, Part 3: Testing and reporting. Defines APCER, BPCER and ACER.
