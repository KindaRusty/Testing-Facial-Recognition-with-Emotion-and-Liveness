# SmartAttend

**English** | [Tiếng Việt](README.vi.md)

## Table of Contents

- [Overview](#overview)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Documentation](#documentation)
- [FAQ and troubleshooting](#faq-and-troubleshooting)
- [Disclaimer](#disclaimer)
- [Team and license](#team-and-license)
- [Attribution](#attribution)
- [References](#references)

## Overview

SmartAttend is a desktop attendance app built for COS30082 Applied Machine Learning. It uses a webcam to recognise registered employees and check whether a face appears live before recording attendance. The PyQt5 app also shows facial expression predictions, flags unknown visitors and suspected spoofs, and exports attendance reports to Excel.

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

These are the paths in [`configs/config.yaml`](configs/config.yaml). Get the checkpoints from the team's Google Drive or ask a team member for access. The repository also contains a [copy of the liveness checkpoint](liveness/mobilenetv3_v2.pth) that you can put at the configured path. See the [weights guide](weights/README.md) for details.

| Model | Path |
|---|---|
| Face recognition | `weights/recognition/triplet_v4_mask_best.pth` |
| Liveness | `weights/liveness/mobilenetv3_v2.pth` |
| Facial expression | `weights/emotion/resnet18_best.pth` |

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

## How it works

![SmartAttend workflow from webcam input through face tracking, liveness, recognition, and expression prediction to local attendance records, history, dashboard, and Excel export](docs/assets/smartattend-workflow.svg)

The app skips recognition and expression prediction for faces classified as `SPOOF`. For a live face, it checks for a match against registered employees. Attendance requires a consistent identity across frames and respects the check-in cooldown. Both suspected spoofs and unknown visitors can trigger security alerts.

## Documentation

| Topic | Where to look |
|---|---|
| Setup on Windows, macOS, or Linux | [Environment setup guide](docs/01_SETUP_MOI_TRUONG.md) (Vietnamese) |
| Camera, model paths, thresholds, and storage | [App configuration](configs/config.yaml) |
| Automated and manual test procedures | [System test plan](docs/SYSTEM_TEST_PLAN.md) (Vietnamese) |
| Evaluation of the three models | [Recognition results](results/tables/TV1/recognition_auc.csv), [liveness results](results/tables/liveness_eval.csv), [expression results](results/tables/emotion_results.csv), and the [ResNet-18 confusion matrix](results/figures/fig4_emotion_confusion.png) |
| Training data and team notes | [Dataset layout](data/README.md), [notebooks](notebooks/), and [project documents](docs/) |

Run `python -m pytest` from the repository root to run the automated test suite.

### Repository layout

| Path | Contents |
|---|---|
| [`src/smartattend/`](src/smartattend/) | Desktop app, detection, recognition, liveness inference, and expression classification |
| [`liveness/`](liveness/) | Liveness data preparation, training, and evaluation tools |
| [`scripts/`](scripts/) | Setup, camera and model checks, and evaluation utilities |
| [`weights/`](weights/) | Local model files at the paths the app expects |
| [`app_data/`](app_data/) | Local runtime data, including the attendance database |
| [`results/`](results/) | Evaluation tables and figures |

## FAQ and troubleshooting

### Why does the model check show `DUMMY`?

The app tries to load real models by default. If a checkpoint is missing or fails to load, it warns you and uses a placeholder for that module. Check the paths in `configs/config.yaml`, then rerun `python scripts/check_models.py --strict`.

### What if the webcam does not open?

Close other apps using the camera and check camera permissions. Try `python scripts/check_webcam.py --camera 1`. If it finds the right camera, use `python -m smartattend.app.main --camera 1` to select it in the app.

### Do I need a GPU or training data?

The desktop app can run on a CPU. To run it with real models, you need the trained checkpoints. The datasets are for training and evaluation.

### Where are attendance records stored?

By default, the app writes records to `app_data/smartattend.db` and saves security snapshots under `app_data/unknown/`. See [runtime data](app_data/README.md).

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

- Bazarevsky et al. (2019). [BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs](https://arxiv.org/abs/1907.05047). Face detector used through MediaPipe.
- He et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). ResNet-18 backbone for recognition and expression classification.
- Howard et al. (2019). [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244). MobileNetV3-Small backbone for liveness detection.
- Goodfellow et al. (2013). [Challenges in Representation Learning: A Report on Three Machine Learning Contests](https://arxiv.org/abs/1307.0414). Source for the FER-2013 expression dataset.
- Zhang et al. (2020). [CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations](https://arxiv.org/abs/2007.12342). Public dataset used in liveness experiments.
