# SmartAttend: Facial Recognition with Emotion & Liveness

**COS30082 Applied Machine Learning** - a real-time, webcam-based enterprise attendance system with:

- **Face verification** using CNN embeddings (Softmax, Triplet, ArcFace), evaluated with ROC/AUC
- **Anti-spoofing** (liveness detection) that rejects printed photos and screen replays
- **Emotion detection** (7 classes) shown as icons with labels
- **PyQt5 GUI** for recognition, new-employee registration and attendance logging

All models are trained or fine-tuned by the team; no pre-trained model is used without further training.

Processing pipeline: **camera → detection → liveness → recognition → emotion**. Faces judged as spoofs stop after the liveness step.

## Team

| Member | Role |
|---|---|
| Nguyen Thanh Kien | Team Leader / Project Manager: planning, pipeline integration, final report, submission |
| Truong Nam Hung | Face Detection & Recognition: detection, embedding and matching, face database, recognition evaluation |
| Bui Tien Hung | Emotion Recognition: dataset preparation, CNN training and fine-tuning, accuracy and confusion-matrix evaluation |
| Nguyen Huu Hieu | Liveness Detection: liveness check, testing against printed-photo and screen-replay attacks |

## Documentation

Team planning documents (in Vietnamese) live in [`docs/`](docs/):

| Topic | File |
|---|---|
| Project overview | [`docs/00_TONG_QUAN_DU_AN.md`](docs/00_TONG_QUAN_DU_AN.md) |
| Environment setup | [`docs/01_SETUP_MOI_TRUONG.md`](docs/01_SETUP_MOI_TRUONG.md) |
| 4-week timeline | [`docs/02_TIMELINE_4_TUAN.md`](docs/02_TIMELINE_4_TUAN.md) |
| Git workflow and module interfaces | [`docs/03_QUY_UOC_VA_INTERFACE.md`](docs/03_QUY_UOC_VA_INTERFACE.md) |
| Report, demo video, submission | [`docs/04_REPORT_VIDEO_NOP_BAI.md`](docs/04_REPORT_VIDEO_NOP_BAI.md) |
| End-to-end system test plan | [`docs/SYSTEM_TEST_PLAN.md`](docs/SYSTEM_TEST_PLAN.md) |
| Group report (Word file the team fills in) and who writes what | [`docs/reports/SmartAttend_Group_Report_DRAFT.docx`](docs/reports/SmartAttend_Group_Report_DRAFT.docx), [`docs/05_PHAN_CONG_REPORT.md`](docs/05_PHAN_CONG_REPORT.md) |
| Per-member task plans | [`docs/members/`](docs/members/) |

## Quick start

```bash
# First-time setup only: create the environment once. If it already exists, skip this command.
conda env create -f environment.yml
conda activate smartattend
# Install PyTorch for your machine FIRST (see docs/01_SETUP_MOI_TRUONG.md, step 5), e.g. CPU-only:
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .

python scripts/setup_folders.py
python scripts/check_env.py
pytest
python scripts/check_webcam.py
```

If `smartattend` already exists or setup was interrupted, do **not** create/import it again. Run `conda activate smartattend` and continue with the first unfinished step. See [the setup guide](docs/01_SETUP_MOI_TRUONG.md) for details.

## Project structure

```
configs/config.yaml        shared configuration (paths, thresholds, runtime hyperparameters)
src/smartattend/
  common/                  module interfaces, similarity metrics, config loader, dummy models
  detection/               Member 1 (Truong Nam Hung): face detection + alignment
  recognition/             Member 1 (Truong Nam Hung): face embedding, face database, matching
  liveness/                Member 2 (Nguyen Huu Hieu): liveness detection
  emotion/                 Member 3 (Bui Tien Hung): emotion recognition
  app/                     Member 4 (Nguyen Thanh Kien): pipeline integration, GUI, attendance log
scripts/                   environment/webcam checks, dataset download
data/ weights/ app_data/   not committed (see the README in each folder)
results/                   figures and tables used in the report
docs/                      project plan
```

## Running the app

```bash
python -m smartattend.app.main               # opens the main window with the webcam
python -m smartattend.app.main --camera 1    # use another camera
```

Real models: copy the weights from Drive into `weights/` (paths in `configs/config.yaml`), then check them before switching `app.use_dummy_models` to `false`:

```bash
python scripts/check_models.py                 # REAL / DUMMY per module, warnings, ms per face
python scripts/check_models.py --image me.jpg  # also times the detector on a real photo
```

## Attribution

- Emotion icons: [Twemoji](https://github.com/twitter/twemoji) by Twitter, Inc. and other contributors, licensed under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
