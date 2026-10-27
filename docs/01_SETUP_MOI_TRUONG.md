# 01 — Hướng dẫn setup môi trường (chi tiết từng bước)

> ⏰ **Hạn chót: hết thứ Ba 27/10.** Mỗi người chạy `python scripts/check_env.py` và gửi ảnh chụp kết quả vào nhóm chat.
> Ai bị lỗi thì báo ngay, **không** để sang tuần sau. Setup chậm 1 ngày là train chậm 1 ngày.

## Mục lục

0. [Tổng quan: setup gồm những gì](#0-tổng-quan)
1. [Yêu cầu máy tính](#1-yêu-cầu-máy-tính)
2. [Cài công cụ nền](#2-cài-công-cụ-nền)
3. [Trưởng nhóm (Kiên) tạo repo cho nhóm](#3-trưởng-nhóm-kiên-tạo-repo)
4. [Clone repo và tạo môi trường Python](#4-clone-repo-và-tạo-môi-trường-python)
5. [Cài PyTorch đúng loại máy](#5-cài-pytorch)
6. [Cài thư viện của dự án](#6-cài-thư-viện-của-dự-án)
7. [Tạo thư mục và kiểm tra môi trường](#7-tạo-thư-mục-và-kiểm-tra)
8. [Kaggle API và tải dataset](#8-kaggle-api-và-tải-dataset)
9. [Google Drive chung của nhóm](#9-google-drive-chung)
10. [Môi trường train trên cloud (Colab / Kaggle)](#10-môi-trường-train-trên-cloud)
11. [Cấu hình VS Code](#11-cấu-hình-vs-code)
12. [Xử lý lỗi thường gặp](#12-xử-lý-lỗi-thường-gặp)

---

## 0. Tổng quan

Nhóm dùng **hai môi trường** với mục đích khác nhau:

| | **Môi trường LOCAL** (laptop của mỗi người) | **Môi trường CLOUD** (Colab / Kaggle) |
|---|---|---|
| Dùng để | Chạy app realtime, webcam, test model, đánh giá, vẽ biểu đồ | **Train model** (cần GPU) |
| Python | 3.11 (conda hoặc venv) | Có sẵn trên nền tảng |
| Cài bằng | `requirements.txt` | `requirements-train.txt` |
| Có mediapipe, PyQt5 | ✅ | ❌ (không cần) |
| Dữ liệu | `data/` trong repo | Copy từ Google Drive hoặc Kaggle Dataset |

**Cấu trúc thư mục của repo:**

```
Project-Facial-Recognition-with-Emotion-and-Liveness/
├── README.md
├── LICENSE
├── .gitignore                  # ignores data/, weights/, app_data/, kaggle.json, *.pth
├── pyproject.toml              # enables "pip install -e ." -> import smartattend anywhere
├── requirements.txt            # LOCAL environment (pinned versions)
├── requirements-train.txt      # CLOUD training environment
├── environment.yml             # creates the Python 3.11 conda env
├── configs/
│   └── config.yaml             # ALL paths, thresholds, runtime hyperparameters
├── docs/                       # project plan (this document)
│   └── members/                # per-member task plans
├── data/                       # (git-ignored) datasets
│   ├── raw/{face_kaggle, spoof_public, spoof_selfcollected, emotion_fer2013}/
│   └── processed/
├── weights/                    # (git-ignored) .pth files; only README.md is tracked
│   └── {recognition, liveness, emotion}/
├── app_data/                   # (git-ignored) SQLite database, unknown-face snapshots
├── notebooks/                  # Colab/Kaggle training notebooks, named by convention
├── results/
│   ├── figures/                # ROC curves, confusion matrices... used directly in the report
│   └── tables/                 # result CSVs, experiments.csv
├── scripts/
│   ├── setup_folders.py        # creates the folders git does not track
│   ├── check_env.py            # environment check
│   ├── check_webcam.py         # webcam + MediaPipe check
│   ├── download_data.sh        # dataset download via the Kaggle CLI
│   └── inspect_face_dataset.py # face dataset check: counts, resolution, pair file
├── src/smartattend/
│   ├── common/                 # interfaces.py, metrics.py, config.py, dummy.py (SHARED)
│   ├── detection/              # TV1 Hùng (face detection + alignment)
│   ├── recognition/            # TV1 Hùng (embedding, face database, matching)
│   ├── liveness/               # TV2 Hiếu
│   ├── emotion/                # TV3 Hưng
│   └── app/                    # TV4 Kiên: pipeline + GUI (+ assets/emotions/ for emotion icons)
└── tests/
    └── test_interfaces.py      # checks every model follows its interface
```

---

## 1. Yêu cầu máy tính

| | Tối thiểu | Khuyến nghị |
|---|---|---|
| Hệ điều hành | Windows 10/11, macOS 12+, Ubuntu 20.04+ | — |
| RAM | 8 GB | 16 GB |
| Ổ trống | 25 GB (chưa tính CelebA-Spoof bản đầy đủ) | 50 GB |
| Webcam | Bắt buộc (laptop có sẵn là được) | Webcam ngoài 1080p cho buổi quay video |
| GPU | Không bắt buộc (train trên cloud) | NVIDIA ≥ 4 GB VRAM hoặc Mac M-series |

> **Máy quay video demo:** chọn **máy mạnh nhất nhóm** (ưu tiên có GPU NVIDIA hoặc Mac M-series) để FPS ổn định. Quyết định trong tuần 1.

---

## 2. Cài công cụ nền

### 2.1 Git
- **Windows:** tải tại https://git-scm.com/download/win. Khi cài, chọn *"Git from the command line and also from 3rd-party software"*. Bộ cài có kèm **Git Bash**, dùng để chạy các file `.sh`.
- **macOS:** mở Terminal, chạy `xcode-select --install`.
- **Ubuntu:** `sudo apt install git`

Khai báo danh tính (bắt buộc, để commit hiện đúng tên):
```bash
git config --global user.name "Ten Cua Ban"
git config --global user.email "email-dang-ky-github@example.com"
```

### 2.2 Anaconda, Miniconda hoặc Python 3.11
- **Đã cài Anaconda Navigator?** Bạn thường đã có Conda; không cần tải riêng hoặc tìm thư mục `conda` trong repo. Trên Windows, mở **Anaconda Prompt** từ menu Start để chạy các lệnh `conda` bên dưới. Nếu không thấy Anaconda Prompt, có thể tạo môi trường bằng Navigator theo mục 4.2.
- **Chưa có Conda?** Cài **Miniconda** (nhẹ hơn, khuyến nghị) tại https://docs.conda.io/en/latest/miniconda.html hoặc **Anaconda Distribution** tại https://www.anaconda.com/download. Cả hai đều dùng được với `environment.yml` của dự án.
- Conda tạo môi trường Python riêng cho dự án, không cần thay đổi Python cài trên máy. Không cài thư viện dự án vào môi trường `base`.
- **Cách B:** cài Python **3.11** tại https://www.python.org/downloads/. Trên Windows nhớ tick **"Add python.exe to PATH"**.

> ❗ **Không dùng Python 3.13.** mediapipe chưa hỗ trợ bản này. Python 3.12 chạy được nhưng nhóm thống nhất dùng 3.11 để tránh lỗi "máy tôi chạy được, máy bạn không".

### 2.3 VS Code + extension
Cài VS Code tại https://code.visualstudio.com/, sau đó cài các extension: **Python**, **Pylance**, **Jupyter**, **GitLens** (không bắt buộc), **Markdown Preview Mermaid Support** (để xem sơ đồ trong docs).

---

## 3. Trưởng nhóm (Kiên) tạo repo

*Chỉ Kiên làm, những người khác bỏ qua mục này.*

1. Repo GitHub: `Project-Facial-Recognition-with-Emotion-and-Liveness`. Vào **Settings → Collaborators**, mời 3 thành viên với quyền **Write**.
2. Tạo nhánh `dev` từ `main`:
   ```bash
   git checkout main && git pull
   git checkout -b dev && git push -u origin dev
   ```
3. Vào **Settings → Branches → Add rule** cho `main`: tick *"Require a pull request before merging"*, đặt 1 người duyệt.
4. Tạo thư mục Google Drive chung (xem mục 9) và chia sẻ quyền **Editor** cho cả nhóm.
5. Tạo file **Google Sheet "GPU booking"** (xem `03_QUY_UOC_VA_INTERFACE.md` mục 6).

---

## 4. Clone repo và tạo môi trường Python

### 4.1 Clone
```bash
# Pick a working folder first, e.g. Documents/
git clone https://github.com/<owner>/Project-Facial-Recognition-with-Emotion-and-Liveness.git
cd Project-Facial-Recognition-with-Emotion-and-Liveness
git checkout dev
```

### 4.2 Tạo môi trường

**Cách A: Conda (Anaconda hoặc Miniconda; khuyến nghị, giống nhau trên mọi hệ điều hành)**

> ⚠️ **Chỉ tạo môi trường một lần.** Nếu bạn đã tạo `smartattend` hoặc đã cài PyTorch/thư viện ở mục 5–6, **không chạy lại lệnh tạo môi trường và không Import lại `environment.yml` trong Navigator**. Lệnh `conda env create` thường báo môi trường đã tồn tại rồi dừng, chứ không cập nhật môi trường đó. Hãy kích hoạt môi trường hiện có rồi tiếp tục từ bước chưa hoàn thành. Nếu xóa/tạo lại môi trường, các gói đã cài thủ công có thể mất; dữ liệu và mã nguồn trong repo là riêng. Không cần xóa hoặc tạo lại môi trường để tiếp tục setup.

Mở terminal mới hoặc quay lại setup sau đó thì chỉ cần chạy:

```bash
conda activate smartattend
```

Nếu lệnh báo môi trường chưa tồn tại, hãy kiểm tra tên trong `conda env list`. Chỉ chạy lệnh tạo bên dưới khi đây là lần setup đầu tiên (hoặc bạn đã chủ động xác nhận môi trường thực sự không còn):

```bash
conda env create -f environment.yml
conda activate smartattend
python --version          # must print Python 3.11.x
```

**Dùng PowerShell hoặc Terminal tích hợp trong VS Code trên Windows lần đầu:**
1. Mở **Anaconda Prompt** từ menu Start. Đây chỉ là bước cấu hình một lần; không cần mở terminal trong thư mục cài Anaconda.
2. Chạy `conda init powershell`, sau đó đóng Anaconda Prompt và mở lại PowerShell/VS Code Terminal.
3. Trong VS Code Terminal, vào thư mục repo rồi chạy `conda activate smartattend` nếu môi trường đã được tạo. Nếu `conda` vẫn chưa được nhận diện, mở lại terminal; nếu vẫn lỗi, dùng Anaconda Prompt để kích hoạt môi trường và tiếp tục các bước cài đặt trong terminal đó. Chỉ tạo môi trường nếu chưa có `smartattend`.

**Nếu dùng Anaconda Navigator (không dùng terminal):**
1. Nếu chưa có môi trường, mở tab **Environments** → chọn **Import**.
2. Chọn file `environment.yml` trong thư mục repo, đặt tên môi trường là `smartattend` nếu được hỏi, rồi bắt đầu import. **Không import lại nếu `smartattend` đã tồn tại hoặc bạn đã cài thêm gói vào đó.**
3. Khi import xong, chọn môi trường `smartattend` → **Open Terminal**. Kiểm tra bằng `python --version` (cần hiện Python 3.11.x), rồi tiếp tục cài PyTorch ở mục 5 và thư viện ở mục 6 trong terminal đó.

> **Tiếp tục setup đã làm dở:** kích hoạt `smartattend`, bỏ qua các bước đã hoàn thành và tiếp tục ở bước kế tiếp. Không chạy lại tuần tự từ đầu.

**Cách B: venv**

| Hệ điều hành | Lệnh |
|---|---|
| Windows (PowerShell) | `py -3.11 -m venv .venv` rồi `.\.venv\Scripts\Activate.ps1` |
| macOS / Linux | `python3.11 -m venv .venv` rồi `source .venv/bin/activate` |

> **Windows:** nếu PowerShell báo *"running scripts is disabled"*, chạy một lần: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Sau khi kích hoạt môi trường, đầu dòng lệnh sẽ hiện `(smartattend)` hoặc `(.venv)`. **Lần nào mở terminal mới cũng phải kích hoạt lại.**

```bash
python -m pip install --upgrade pip
```

---

## 5. Cài PyTorch

> ❗ **Phải cài PyTorch TRƯỚC `requirements.txt`.** Nếu cài sau, `timm` sẽ kéo bản torch mặc định, và trên Windows đó là bản **chỉ chạy CPU**.

Kiểm tra máy có GPU NVIDIA không: mở terminal, gõ `nvidia-smi`. Nếu hiện bảng thông tin GPU là **có**.

| Loại máy | Lệnh cài |
|---|---|
| **Windows/Linux có GPU NVIDIA** | `pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121` |
| **Windows/Linux không có GPU** | `pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu` |
| **macOS (Intel hoặc M1/M2/M3)** | `pip install torch==2.4.1 torchvision==0.19.1` |

Kiểm tra:
```bash
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
# Mac M-series: python -c "import torch; print(torch.backends.mps.is_available())"
```
Máy có GPU NVIDIA mà vẫn ra `CUDA: False` → cập nhật driver NVIDIA, rồi cài lại bằng dòng lệnh `cu121`.

---

## 6. Cài thư viện của dự án

```bash
pip install -r requirements.txt
pip install -e .
```

- `requirements.txt` đã **pin phiên bản** và đã kiểm tra có bản cài sẵn (wheel) cho Python 3.11 trên Windows, macOS (Apple Silicon) và Linux.
- `pip install -e .` cài package `smartattend` ở chế độ "editable". Sau đó, từ bất kỳ file hay notebook nào cũng viết được `from smartattend.common.interfaces import FaceEmbedder`, và mọi thay đổi trong `src/` có hiệu lực ngay, không cần cài lại.

**Vì sao pin các gói này:**

| Gói | Phiên bản | Lý do |
|---|---|---|
| numpy | 1.26.4 | mediapipe 0.10.14 không chạy với numpy 2 |
| opencv-contrib-python | 4.10.0.84 | mediapipe đã kéo gói này. **Không cài thêm `opencv-python`**, vì hai gói cùng tạo module `cv2` và sẽ đè lên nhau |
| jax / jaxlib | 0.4.30 | mediapipe kéo jax mà không giới hạn phiên bản; jax mới có thể đòi numpy 2 |
| protobuf | 4.25.5 | mediapipe yêu cầu bản `<5` |

---

## 7. Tạo thư mục và kiểm tra

```bash
python scripts/setup_folders.py     # creates data/raw/..., weights/..., app_data/...
python scripts/check_env.py         # checks Python, packages, GPU, folders
pytest                              # interface tests (expect "5 passed")
python scripts/check_webcam.py      # opens the webcam, shows face boxes + FPS, press Q to quit
```

**Kết quả mong đợi của `check_env.py`:** mọi dòng `[ OK ]`. Các dòng `[WARN] data/raw/... is empty` là bình thường cho tới khi tải dataset (mục 8). Một dòng `[WARN] No GPU` cũng chấp nhận được vì train trên cloud. Dòng cuối phải là `ALL GOOD`.

📸 **Chụp màn hình kết quả `check_env.py` và `check_webcam.py` (có khung xanh quanh mặt), gửi vào nhóm chat.**

---

## 8. Kaggle API và tải dataset

   ### 8.1 Lấy Legacy API Credentials (mỗi người tự làm)
   1. Đăng nhập Kaggle, mở [Settings → API](https://www.kaggle.com/settings/api). Kéo xuống phần **Legacy API Credentials** rồi chọn **Create Legacy API Key** để tải `kaggle.json`.
   2. Đặt `kaggle.json` vào thư mục `.kaggle` trong thư mục người dùng:

   | Hệ điều hành | Vị trí |
   |---|---|
   | Windows | `%USERPROFILE%\.kaggle\kaggle.json` (ví dụ `C:\Users\Hung\.kaggle\kaggle.json`) |
   | macOS / Linux | `~/.kaggle/kaggle.json`, sau đó chạy `chmod 600 ~/.kaggle/kaggle.json` |

      Trên Windows, mở thư mục bằng PowerShell: `explorer "$env:USERPROFILE\.kaggle"`. Nếu thư mục chưa tồn tại, tạo bằng `New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle"`.

   3. Kiểm tra xác thực: `kaggle datasets list -s fer2013` → hiện danh sách là thành công.

   > 🔒 `kaggle.json` chứa thông tin đăng nhập bí mật. Không gửi qua chat hoặc commit vào GitHub.

### 8.2 Tải dataset

Dataset face là **Kaggle competition** `11-785-fall-20-homework-2-part-2` (đã điền sẵn trong `scripts/download_data.sh`). **Trước lần tải đầu tiên**, người tải phải đăng nhập Kaggle, mở https://www.kaggle.com/competitions/11-785-fall-20-homework-2-part-2/rules và **chấp nhận luật**, nếu không sẽ bị lỗi 403. Hiếu điền slug dataset spoof; Hưng kiểm tra slug FER-2013. Dataset thường cũng có thể yêu cầu bấm **"I Understand and Accept"**.

Sau khi tải dataset face, chạy `python scripts/inspect_face_dataset.py` để xem độ phân giải, số ID và kiểm tra file cặp.

```bash
# macOS / Linux / Git Bash on Windows
bash scripts/download_data.sh face       # downloaded by Nam Hung (TV1)
bash scripts/download_data.sh emotion    # downloaded by Tien Hung (TV3)
bash scripts/download_data.sh spoof      # downloaded by Huu Hieu (TV2)
```

**Ai tải gì và tải lên đâu:**

| Dataset | Người tải | Vị trí local | Sau khi tải |
|---|---|---|---|
| Face Kaggle của môn học (competition) | Hùng | `data/raw/face_kaggle/` | Chạy `inspect_face_dataset.py`: đủ `classification_data/`, `verification_data/`, `verification_pairs_val.txt`; 0 đường dẫn hỏng |
| FER-2013 | Hưng | `data/raw/emotion_fer2013/` | Kiểm tra có `train/` và `test/`, mỗi thư mục có 7 thư mục con |
| Anti-spoofing công khai | Hiếu | `data/raw/spoof_public/` | ⚠️ CelebA-Spoof bản đầy đủ rất nặng (hàng chục GB), chỉ tải một phần |
| Dữ liệu tự quay | Hiếu | `data/raw/spoof_selfcollected/` | Upload bản gốc lên Drive `SmartAttend/data/` |

**Kiên và người không train module đó không cần tải đủ dataset.** Chỉ cần weights từ Drive là chạy được app.

---

## 9. Google Drive chung

Kiên tạo cấu trúc sau và chia sẻ quyền Editor cho cả nhóm:

```
SmartAttend/                       (Google Drive)
├── data/
│   ├── face_kaggle.zip            # zipped copy for fast transfer to Colab
│   ├── emotion_fer2013.zip
│   ├── spoof_public_subset.zip
│   └── spoof_selfcollected/       # original self-recorded videos (team-only)
├── weights/
│   ├── recognition/
│   ├── liveness/
│   └── emotion/
├── checkpoints/                   # in-training checkpoints (delete once a _best file exists)
├── report/                        # report drafts (Google Docs) + figures
└── video/                         # rehearsal takes + final recording
```

> **Vì sao dùng file .zip trên Drive:** Colab đọc hàng trăm nghìn ảnh nhỏ trực tiếp từ Drive **cực kỳ chậm**. Copy 1 file zip rồi giải nén vào ổ local của Colab nhanh hơn hàng chục lần.

---

## 10. Môi trường train trên cloud

### 10.1 Chọn nền tảng

| | Kaggle Notebook (khuyến nghị cho job dài) | Google Colab (free) |
|---|---|---|
| GPU | T4 ×2 hoặc P100 | T4 (không đảm bảo luôn có) |
| Hạn mức | Khoảng **30 giờ/tuần/tài khoản**, phiên tối đa 12 giờ | Không công bố; có thể bị ngắt sau vài giờ |
| Chạy nền khi tắt trình duyệt | ✅ "Save Version → Save & Run All" | ❌ |
| Dữ liệu | Thêm dataset qua "Add Input" | Copy từ Drive |

**Quy tắc:** job train dài hơn 2 giờ chạy trên **Kaggle (Save & Run All)**. Thử nghiệm nhanh thì dùng Colab.

### 10.2 Đưa code private lên cloud
Repo private nên cần token:
1. GitHub → **Settings → Developer settings → Personal access tokens → Fine-grained tokens** → chỉ cấp quyền *Contents: Read-only* cho repo này, hạn 60 ngày.
2. **Colab:** biểu tượng 🔑 (Secrets) → thêm `GH_TOKEN`. **Kaggle:** *Add-ons → Secrets* → thêm `GH_TOKEN`.

### 10.3 Mẫu notebook train (copy làm ô đầu tiên của mọi notebook)

**Google Colab:**
```python
# === Cell 1: Setup (Colab) ===
from google.colab import drive, userdata
drive.mount('/content/drive')

token = userdata.get('GH_TOKEN')
!git clone -b dev https://{token}@github.com/<owner>/Project-Facial-Recognition-with-Emotion-and-Liveness.git /content/repo
%cd /content/repo
!pip install -q -r requirements-train.txt && pip install -q -e .

# Copy the zip from Drive to local disk and unzip (much faster than reading files from Drive)
!mkdir -p data/raw && cp /content/drive/MyDrive/SmartAttend/data/face_kaggle.zip /content/
!unzip -q /content/face_kaggle.zip -d data/raw/face_kaggle

import torch; print(torch.__version__, torch.cuda.get_device_name(0))
CKPT_DIR = '/content/drive/MyDrive/SmartAttend/checkpoints'   # save checkpoints straight to Drive
```

**Kaggle Notebook** (Settings: Accelerator = GPU, Internet = On):
```python
# === Cell 1: Setup (Kaggle) ===
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret('GH_TOKEN')
!git clone -b dev https://{token}@github.com/<owner>/Project-Facial-Recognition-with-Emotion-and-Liveness.git /kaggle/working/repo
%cd /kaggle/working/repo
!pip install -q -r requirements-train.txt && pip install -q -e .

# Datasets added via "Add Input" live in /kaggle/input/<name>/ -> symlink instead of copying
# The face dataset is a competition: Add Input -> Competitions -> 11-785-fall-20-homework-2-part-2
!mkdir -p data/raw && ln -s /kaggle/input/11-785-fall-20-homework-2-part-2 data/raw/face_kaggle

import torch; print(torch.__version__, torch.cuda.device_count(), 'GPU')
CKPT_DIR = '/kaggle/working/checkpoints'   # download after the run finishes, then upload to Drive
```

### 10.4 Quy tắc khi train trên cloud
- **Lưu checkpoint mỗi epoch** vào `CKPT_DIR`. Colab ngắt giữa chừng là chuyện bình thường.
- Viết code để **chạy tiếp được từ checkpoint** (lưu cả model, optimizer, scheduler, epoch).
- Cố định seed (`torch.manual_seed(42)`, `numpy`, `random`) để kết quả tái lập được và viết vào report.
- Dùng **mixed precision** (`torch.autocast`) để train nhanh hơn khoảng 1,5–2 lần trên T4.
- Sau mỗi lần train, **ghi một dòng vào `results/tables/experiments.csv`** (xem `03_QUY_UOC_VA_INTERFACE.md` mục 7).
- Đặt tên notebook: `notebooks/<tv>_<module>_<mô-tả>.ipynb`, ví dụ `tv1_recognition_triplet_batchhard.ipynb`. Trước khi commit chọn **Clear All Outputs**, nếu không file sẽ rất nặng.

---

## 11. Cấu hình VS Code

1. Mở thư mục repo trong VS Code.
2. `Ctrl/Cmd + Shift + P` → **Python: Select Interpreter** → chọn `smartattend` (conda) hoặc `.venv`.
3. Notebook local: góc trên bên phải chọn kernel trùng với môi trường trên.
4. Mở terminal trong VS Code (`Ctrl + \``): môi trường phải tự kích hoạt, đầu dòng hiện `(smartattend)`.

---

## 12. Xử lý lỗi thường gặp

| Lỗi | Nguyên nhân | Cách sửa |
|---|---|---|
| `ERROR: No matching distribution found for mediapipe==0.10.14` | Sai phiên bản Python (3.13 hoặc 3.9) | Tạo lại môi trường bằng Python 3.11 |
| `numpy.core.multiarray failed to import` / `_ARRAY_API not found` | Có thư viện nào đó nâng numpy lên 2.x | `pip install numpy==1.26.4` |
| `AttributeError: module 'cv2' has no attribute ...` | Cài cả `opencv-python` lẫn `opencv-contrib-python` | `pip uninstall -y opencv-python opencv-contrib-python` rồi `pip install opencv-contrib-python==4.10.0.84` |
| `CUDA: False` dù máy có GPU NVIDIA | Đã cài torch bản CPU | `pip uninstall -y torch torchvision` rồi cài lại lệnh `cu121` ở mục 5 |
| Webcam không mở (macOS) | Terminal/VS Code chưa có quyền camera | System Settings → Privacy & Security → Camera → bật cho Terminal/VS Code, sau đó **mở lại** ứng dụng |
| Webcam không mở (Windows) | Zoom/Teams/Camera app đang giữ camera | Tắt các app đó; thử `python scripts/check_webcam.py --camera 1` |
| PyQt5 báo `could not load the Qt platform plugin "xcb"` (Ubuntu) | Thiếu thư viện hệ thống | `sudo apt install libxcb-xinerama0 libxkbcommon-x11-0 libxcb-cursor0` |
| PyQt5 và OpenCV xung đột plugin Qt (Linux) | OpenCV mang theo Qt riêng | Đặt `os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)` sau khi import cv2, trước khi tạo `QApplication` |
| `kaggle: 403 Forbidden` | Chưa đồng ý điều khoản dataset | Vào trang dataset trên Kaggle → bấm *I Understand and Accept* |
| `OSError: Could not find kaggle.json` | Sai vị trí file | Xem bảng mục 8.1 |
| `ModuleNotFoundError: smartattend` | Chưa cài package hoặc chọn nhầm interpreter | `pip install -e .` trong đúng môi trường; kiểm tra lại mục 11 |
| Colab: `CUDA out of memory` | Batch quá lớn | Giảm `batch_size` một nửa; bật mixed precision |
| Colab bị ngắt giữa chừng | Hết hạn mức / không tương tác | Chạy tiếp từ checkpoint; chuyển job dài sang Kaggle |

---

## ✅ Checklist hoàn thành setup (mỗi người tự tick)

- [ ] Cài Git, Anaconda/Miniconda/Python 3.11, VS Code
- [ ] Clone repo, đang ở nhánh `dev`
- [ ] Tạo và kích hoạt môi trường `smartattend`
- [ ] Cài PyTorch **trước**, đúng loại máy
- [ ] `pip install -r requirements.txt` và `pip install -e .` không lỗi
- [ ] `python scripts/setup_folders.py`
- [ ] `python scripts/check_env.py`: không còn `[FAIL]`
- [ ] `pytest`: 5 passed
- [ ] `python scripts/check_webcam.py`: thấy khung mặt và FPS
- [ ] Có `kaggle.json` đúng vị trí, `kaggle datasets list` chạy được
- [ ] Truy cập được Google Drive `SmartAttend/`
- [ ] Tạo `GH_TOKEN` và lưu vào Secrets của Colab **và** Kaggle
- [ ] Gửi ảnh chụp kết quả vào nhóm chat
