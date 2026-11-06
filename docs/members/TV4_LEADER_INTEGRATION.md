# TV4 — Nguyễn Thành Kiên: Team Leader / Project Manager + Integration

> **Theo Team Agreement:** *"Plans tasks and tracks progress, integrates all modules into one pipeline (camera input → detection → liveness → recognition → emotion), and edits the final report. Kiên is also responsible for submitting deliverables and is the main contact who asks the lecturer questions for the group."*
> **Thư mục:** `src/smartattend/app/` · **Mục config:** `app:`
> **Interface:** không cài đặt model nào. Kiên **sử dụng** cả 4 interface + API `FaceDatabase` của Hùng để ghép thành một pipeline
> **Mục chấm điểm liên quan:** User Interface (5đ) · tích hợp ảnh hưởng **cả 3 mục kia** · Project Report (biên tập) · Innovation (10đ)

> 💡 **Nguyên tắc tích hợp:** đừng chờ model thật. Tuần 1–2 dựng **toàn bộ pipeline với model giả** (`smartattend.common.dummy`). Khi weights thật đến, chỉ cần đổi `use_dummy_models: false`. Mọi rủi ro tích hợp được phát hiện từ sớm.

---

## 1. Ba vai trò của Kiên

| Vai trò | Việc cụ thể | Thời gian ước tính |
|---|---|---|
| **Project Manager** | Lập và cập nhật kế hoạch; **bảng theo dõi tiến độ** (GitHub Projects); chủ trì họp CN và check-in thứ Tư; xét 2 mốc kiểm tra; **liên hệ giảng viên**; quản lý repo, Drive, GPU booking | ~1,5 giờ/tuần |
| **Integration + GUI** | Pipeline `camera → detection → liveness → recognition → emotion`; giao diện PyQt5; luồng đăng ký (giao diện); logic và log điểm danh; tối ưu FPS | Phần lớn thời gian |
| **Biên tập report + nộp bài** | `plot_style.py`; gom hình/bảng vào `results/`; **ghép và biên tập final report**; kịch bản và đạo diễn video; nộp mọi sản phẩm | Tuần 4 + tuần report |

---

## 2. Mục tiêu và sản phẩm

| Sản phẩm | Hạn | Bắt buộc? |
|---|---|---|
| Hỏi tutor 3 câu; repo, Drive, GPU booking, bảng tiến độ | T3 27/10 | ✅ |
| Pipeline + GUI chạy với **model giả** (dùng detector của Hùng) | CN 1/11 | ✅ |
| `plot_style.py` dùng chung | T4 4/11 | ✅ |
| Đăng ký (giao diện) + nhận diện + logic điểm danh | CN 8/11 | ✅ |
| Pipeline chạy với **model thật**, FPS ≥ 10 | CN 15/11 | ✅ |
| Innovation: **cảnh báo người lạ + báo cáo điểm danh** | T3 17/11 | ✅ (cá nhân) |
| Mọi hình/bảng cho report đã gom đủ | T4 18/11 | ✅ |
| Kịch bản video · ghép report · nộp bài | 18/11 · 25/11 · 28/11 | ✅ |

**File cần tạo:**
```
src/smartattend/app/
├── main.py            # entry point:  python -m smartattend.app.main
├── models_loader.py   # reads config -> returns real or dummy models (falls back with a warning)
├── torch_models.py    # Torch inference wrappers for recognition and emotion
├── tracker.py         # IoU face tracking across frames for per-person smoothing
├── gallery.py         # in-memory face gallery (stand-in for Hùng's FaceDatabase)
├── pipeline.py        # detection -> liveness -> recognition -> emotion, attendance decisions. NO Qt dependency
├── attendance.py      # check-in decision: REAL streak, identity vote, cooldown
├── attendance_db.py   # attendance table (emotion_log / unknown_events are added with their innovations)
├── registration.py    # registration capture + unknown-banner timer. NO Qt dependency
├── video_thread.py    # QThread: reads the webcam, runs the pipeline, emits signals to the GUI
├── main_window.py     # main window
├── overlay.py         # face boxes and captions drawn on the video
├── dialogs.py         # registration dialog (calls FaceDatabase.enroll from Hùng)
├── alerts.py          # (innovation) unknown-visitor alerts
├── reports.py         # (innovation) CSV/Excel export
└── assets/emotions/   # icons provided by Hưng
src/smartattend/common/plot_style.py   # shared figure style for the report
```

---

## 3. Công việc theo ngày (việc rủi ro và việc người khác chờ xếp trước)

### 🟦 Tuần 1 (26/10 → 1/11): ~15 giờ

| Ngày | Việc | Giờ | Ghi chú |
|---|---|---|---|
| **T2 26** | **Gửi email hỏi giảng viên 3 câu** (`00_TONG_QUAN_DU_AN.md` mục 8) | 0,5 | 💣 Câu trả lời ảnh hưởng cả plan |
| T2 26 | Repo: mời thành viên, nhánh `dev`, bảo vệ `main`; Drive `SmartAttend/`; Sheet GPU booking | 1,5 | `01_SETUP_MOI_TRUONG.md` mục 3 |
| T2 26 | **Bảng tiến độ** GitHub Projects: cột *To do / In progress / Review / Done*, nhập toàn bộ việc từ `docs/members/` | 1 | Cả nhóm cập nhật thẻ của mình |
| T2 26 – T3 27 | Setup của mình + **hỗ trợ setup cho cả nhóm** | 3 | Hạn T3 27 |
| T4 28 – T5 29 | `video_thread.py` + `main_window.py`: hiện webcam trong cửa sổ, chạy trên thread riêng | 3 | |
| T6 30 | `pipeline.py` khung với **model giả** + detector của Hùng (giao T5 29) | 3 | Chưa có detector thì tạm gọi MediaPipe trực tiếp |
| T7 31 | 🎬 **Tham gia buổi quay spoof** của Hiếu | 2 | |
| CN 1/11 | **Demo pipeline khung** (khung mặt + "Unknown" + REAL + neutral) · chủ trì họp | 1 | |

### 🟩 Tuần 2 (2/11 → 8/11): ~13 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 2 – T3 3 | **Giao diện đăng ký** (mục 4.4): banner "Unknown person", hộp thoại, chụp 8 ảnh có kiểm tra chất lượng. Lúc đầu lưu tạm; nối `FaceDatabase.enroll` khi Hùng giao (T5 5) | 3 |
| T4 4 | **`plot_style.py`** → gửi nhóm | 2 |
| T5 5 | `tracker.py` + **logic điểm danh** (mục 4.5) + `attendance_db.py` | 3 |
| T6 6 | Bảng điều khiển bên phải: tên, badge liveness, icon cảm xúc, danh sách điểm danh hôm nay | 2,5 |
| T7 7 – CN 8 | 🚩 **Mốc 1** (chủ trì): nhận weights; `models_loader.py`; quyết định dự phòng cho module nào trễ | 2,5 |

### 🟨 Tuần 3 (9/11 → 15/11): ~15 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 9 – T3 10 | **Tích hợp model thật**; đo FPS và độ trễ từng module (mục 4.7); **test ngưỡng nhận diện cùng Hùng** | 4 |
| T4 11 | Tối ưu FPS; thống nhất schema `emotion_log` với Hưng | 2,5 |
| T5 12 – T6 13 | **Innovation:** `alerts.py` + `reports.py` (mục 5) | 4 |
| T7 14 | **Nháp report:** Introduction, System Framework (vẽ sơ đồ), 3.5 | 2,5 |
| CN 15 | Gom hình/bảng hiện có vào `results/`; 🚩 **Mốc 2** (chủ trì): chạy liên tục 10 phút không crash | 2 |

### 🟥 Tuần 4 (16/11 → 22/11): ~12 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 16 – T3 17 | Tích hợp innovation của Hùng, Hiếu, Hưng; review và merge PR | 4 |
| **T4 18** | 🔒 **Chốt code:** merge `dev` → `main`, tag `v1.0` · **hạn gom đủ hình/bảng** · viết kịch bản video · cập nhật `README.md` | 3 |
| T5 19 – T6 20 | Đạo diễn **2–3 buổi tập**; chuẩn bị OBS; tổ chức **buổi giảng chéo** | 3 |
| T7 21 | 🎬 **Quay video chính thức**; upload; kiểm tra link | 2 |

### ⬛ Tuần report: ~12 giờ
**Biên tập final report** (T4 25): ghép các phần, thống nhất giọng văn và thuật ngữ, kiểm tra ≤ 12 trang, đánh số hình/bảng, kiểm tra trích dẫn; chuẩn bị file zip source code; **nộp mọi sản phẩm T7 28/11 trước 12:00**.

---

## 4. Đặc tả kỹ thuật

### 4.1 Pipeline theo thứ tự trong agreement

```
camera ──► detection (Hùng) ──► liveness (Hiếu) ──┬── SPOOF ──► red box, stop (skip recognition + emotion)
                                                   └── REAL ──► recognition (Hùng) ──► emotion (Hưng) ──► GUI + attendance log
```

**Vì sao xếp theo thứ tự này:**
- **Liveness đứng trước recognition:** mặt giả bị chặn ngay, không bao giờ được nhận diện hay ghi điểm danh. Cách này cũng tiết kiệm tính toán vì không phải chạy 2 model phía sau.
- **Emotion đứng sau recognition:** cảm xúc được gắn với đúng nhân viên, nên mới ghi được `emotion_log` cho innovation của Hưng.

### 4.2 Kiến trúc thread

```
┌──────────────── VideoThread (QThread) ────────────────┐
│ while running:                                         │
│   frame = cap.read()                                   │
│   faces = detector.detect(frame)                       │
│   results = pipeline.process(frame_idx, faces)         │──signal(QImage, results)──► MainWindow (GUI thread)
└────────────────────────────────────────────────────────┘                           DRAWS only, no inference
```

**Không bao giờ chạy model trong GUI thread.** Giao diện sẽ đơ và có thể crash khi quay video.

### 4.3 Bố cục giao diện

```
┌───────────────────────────────────────────┬──────────────────────────┐
│                                           │  👤 John Smith            │
│                                           │  ID: EMP001  (0.87)      │
│        VIDEO WEBCAM                       │  ─────────────────────── │
│        + coloured face box:               │  🟢 REAL (0.96)           │
│          green  = employee + REAL         │  ─────────────────────── │
│          yellow = unknown person          │  😊 Happy (0.78)          │
│          red    = SPOOF                   │  ─────────────────────── │
│                                           │  ✅ Checked in at 08:31   │
│                                           │                          │
├───────────────────────────────────────────┤  Today (12):             │
│ ⚠️ Unknown person – click [Register]       │  08:31 John Smith        │
├───────────────────────────────────────────┤  08:29 Jane Doe ...      │
│ [Register] [History] [Dashboard] [Export report] [Settings]   FPS 14 │
└──────────────────────────────────────────────────────────────────────┘
```

### 4.4 Luồng đăng ký (giao diện của Kiên, lưu trữ của Hùng)

1. Một mặt REAL không khớp ai trong ≥ 2 giây → banner vàng "Unknown person".
2. Bấm **[Register]** → hộp thoại nhập **Full name** và **Employee ID**.
3. **Chụp 8 ảnh** trong khoảng 3 giây, nhắc "Turn your head slightly left/right". Mỗi ảnh phải đạt: detector score ≥ 0,8; không mờ (phương sai Laplacian > khoảng 80); liveness = REAL.
4. Gọi `FaceDatabase.find_duplicate()` → nếu trùng, cảnh báo "Possibly already registered as X".
5. Gọi `FaceDatabase.enroll()`. Hùng lo phần lấy trung bình embedding và lưu trữ.

### 4.5 Logic điểm danh

Chỉ ghi điểm danh khi **cùng một track** thoả mãn đồng thời:
- REAL liên tục ≥ `live_frames_required` (8) frame
- `FaceDatabase.identify()` trả về cùng một người ở ≥ 5/8 frame gần nhất (bỏ phiếu đa số)
- Người đó chưa được ghi trong `attendance_cooldown_minutes` (30) phút gần nhất
- (Nếu bật innovation của Hiếu) đã vượt qua thử thách

### 4.6 Phần database của Kiên

Dùng chung file `app_data/smartattend.db` với Hùng. Bảng `employees` và `embeddings` thuộc Hùng (`TV1_FACE_DETECTION_RECOGNITION.md` mục 3.5).

```sql
CREATE TABLE IF NOT EXISTS attendance (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id    INTEGER NOT NULL REFERENCES employees(id),
    timestamp      TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    match_score    REAL,
    liveness_score REAL,
    emotion        TEXT
);
CREATE TABLE IF NOT EXISTS emotion_log (          -- Hưng's innovation
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL REFERENCES employees(id),
    timestamp   TEXT NOT NULL,
    emotion     TEXT NOT NULL,
    confidence  REAL
);
CREATE TABLE IF NOT EXISTS unknown_events (       -- Kiên's innovation
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    visitor_key   INTEGER NOT NULL,     -- same unknown visitor -> same key (embedding clustering)
    timestamp     TEXT NOT NULL,
    event_type    TEXT NOT NULL,        -- 'unknown' | 'spoof_attempt'
    snapshot_path TEXT
);
```

### 4.7 Tối ưu FPS (mục tiêu ≥ 10 FPS)

| Kỹ thuật | Tác dụng |
|---|---|
| Đọc webcam ở 640×480 | Detector nhanh hơn rõ rệt |
| Liveness đứng đầu: mặt SPOOF bỏ qua 2 model sau | Giảm chi phí khi bị tấn công |
| Emotion mỗi 3 frame (`every_n_frames`) | Giảm khoảng 2/3 chi phí emotion |
| Embedding: chỉ tính lại khi có track mới hoặc mỗi 5 frame | Nhận diện không cần chạy mọi frame |
| `torch.no_grad()` + `model.eval()` + `torch.set_num_threads(4)` | Bắt buộc |
| Chỉ xử lý **mặt lớn nhất** nếu FPS thấp | Phù hợp kịch bản điểm danh từng người |

**Đo và ghi vào report (mục 4.4):**

| Module | ms/frame (máy quay demo) |
|---|---|
| Detection | |
| Liveness | |
| Recognition | |
| Emotion | |
| **Tổng / FPS** | |

### 4.8 `plot_style.py`

```python
# src/smartattend/common/plot_style.py
import matplotlib.pyplot as plt

from smartattend.common.config import REPO_ROOT

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def apply_style():
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.prop_cycle": plt.cycler(color=PALETTE)})


def save_fig(fig, name: str):
    out = REPO_ROOT / "results" / "figures" / f"{name}.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    return out
```

---

## 5. Innovation: cảnh báo người lạ và báo cáo điểm danh

**Lý do:** hệ thống điểm danh cơ bản chỉ phục vụ nhân viên. Doanh nghiệp còn cần **an ninh** (ai lạ đang vào văn phòng? ai đang thử gian lận bằng ảnh?) và **dữ liệu dùng được ngay** cho quản lý và bộ phận lương (đi muộn, vắng mặt).

**Phương pháp:**
1. **Gom người lạ theo cụm:** khi gặp mặt REAL không khớp nhân viên nào, so embedding với các *người lạ* đã gặp (cùng thước đo và ngưỡng với `FaceDatabase`). Khớp → cùng `visitor_key`, tăng số lần xuất hiện; không khớp → `visitor_key` mới. Nhờ vậy một người lạ đứng trước camera 1 phút **không** bị tính thành 900 sự kiện.
2. **Cảnh báo:** người lạ xuất hiện ≥ `unknown_alert_count` lần, **hoặc** có **tấn công giả mạo** (SPOOF liên tục) → lưu ảnh vào `app_data/unknown/`, ghi `unknown_events`, hiện panel cảnh báo đỏ kèm ảnh thu nhỏ, phát âm thanh.
3. **Báo cáo:** nút [Export report] → chọn khoảng ngày → file Excel (`pandas` + `openpyxl`) gồm 3 sheet: *Attendance* (giờ vào, cột **Late** nếu sau giờ quy định, ví dụ 09:00), *Absences*, *Security events*.

**Đánh giá:**

| Kịch bản | Số lần thử | Kết quả mong đợi | Kết quả thực tế |
|---|---|---|---|
| 1 người lạ đứng trước camera 60 giây | 10 | 1 `visitor_key` | |
| 2 người lạ khác nhau lần lượt | 10 | 2 `visitor_key` | |
| Tấn công bằng ảnh điện thoại | 10 | 1 cảnh báo `spoof_attempt` | |
| Báo cáo khớp dữ liệu DB | 3 khoảng ngày | 100% khớp | |

---

## 6. Phụ thuộc với người khác

| Cần gì | Từ ai | Khi nào |
|---|---|---|
| `MediaPipeFaceDetector` | Hùng | T5 29/10 |
| API `FaceDatabase` | Hùng | T5 5/11 |
| Weights + `TorchFaceEmbedder` | Hùng | CN 8/11 |
| Weights + `TorchLivenessChecker` | Hiếu | CN 8/11 |
| Weights + `TorchEmotionClassifier` + icon | Hưng | CN 8/11 |
| Ngưỡng nhận diện cuối cùng | Hùng | T3 10/11 |
| Innovation để tích hợp | Hùng, Hiếu, Hưng | T3 17/11 |
| Phần viết report của từng người | Cả nhóm | T3 24/11 |
| **Giao cho cả nhóm:** câu trả lời của giảng viên | → Cả nhóm | T3 27/10 |
| **Giao cho cả nhóm:** `plot_style.py` | → Cả nhóm | T4 4/11 |

---

## 7. Chuẩn bị phỏng vấn

1. Mô tả luồng xử lý một frame, theo đúng thứ tự camera → detection → liveness → recognition → emotion. Vì sao liveness đứng trước recognition?
2. Vì sao phải chạy model trong thread riêng?
3. Làm sao tránh ghi điểm danh trùng, hoặc ghi nhầm khi có người giơ ảnh?
4. FPS của hệ thống là bao nhiêu? Module nào chậm nhất? Đã tối ưu những gì?
5. Hệ thống lưu gì trong database? Vì sao không lưu ảnh khuôn mặt nhân viên?
6. Thuật toán gom cụm người lạ hoạt động thế nào? Hạn chế của nó là gì?
7. Là PM, bạn theo dõi tiến độ và xử lý module bị trễ như thế nào? (Hai mốc kiểm tra + phương án dự phòng.)
