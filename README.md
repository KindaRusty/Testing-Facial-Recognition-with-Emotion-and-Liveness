# SmartAttend: Facial Recognition with Emotion & Liveness

**COS30082 Applied Machine Learning** - a real-time, webcam-based enterprise attendance system with:

- **Face verification** using CNN embeddings (Softmax, Triplet, ArcFace), evaluated with ROC/AUC
- **Anti-spoofing** (liveness detection) that rejects printed photos and screen replays
- **Emotion detection** (7 classes) shown as icons with labels
- **PyQt5 GUI** for recognition, new-employee registration and attendance logging

All models are trained or fine-tuned by the team; no pre-trained model is used without further training.

## Documentation

Team planning documents (in Vietnamese) live in [`docs/`](docs/):

| Topic | File |
|---|---|
| Project overview | [`docs/00_TONG_QUAN_DU_AN.md`](docs/00_TONG_QUAN_DU_AN.md) |
| Environment setup | [`docs/01_SETUP_MOI_TRUONG.md`](docs/01_SETUP_MOI_TRUONG.md) |
| 4-week timeline | [`docs/02_TIMELINE_4_TUAN.md`](docs/02_TIMELINE_4_TUAN.md) |
| Git workflow and module interfaces | [`docs/03_QUY_UOC_VA_INTERFACE.md`](docs/03_QUY_UOC_VA_INTERFACE.md) |
| Report, demo video, submission | [`docs/04_REPORT_VIDEO_NOP_BAI.md`](docs/04_REPORT_VIDEO_NOP_BAI.md) |
| Per-member task plans | [`docs/members/`](docs/members/) |

## Quick start

```bash
conda env create -f environment.yml && conda activate smartattend
# Install PyTorch for your machine FIRST (see docs/01_SETUP_MOI_TRUONG.md, step 5), e.g. CPU-only:
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .

python scripts/setup_folders.py
python scripts/check_env.py
pytest
python scripts/check_webcam.py
```

## Project structure

```
configs/config.yaml        shared configuration (paths, thresholds, runtime hyperparameters)
src/smartattend/
  common/                  module interfaces, similarity metrics, config loader, dummy models
  recognition/             Member 1: face verification
  liveness/                Member 2: anti-spoofing
  emotion/                 Member 3: emotion detection
  app/                     Member 4: face detection, GUI, database
scripts/                   environment/webcam checks, dataset download
data/ weights/ app_data/   not committed (see the README in each folder)
results/                   figures and tables used in the report
docs/                      project plan
```

## Running the app

```bash
python -m smartattend.app.main     # implemented by Member 4 in weeks 1-2
```

## Attribution

- Emotion icons: [Twemoji](https://github.com/twitter/twemoji), licensed under CC-BY 4.0 (added once Member 3 commits the icons)
