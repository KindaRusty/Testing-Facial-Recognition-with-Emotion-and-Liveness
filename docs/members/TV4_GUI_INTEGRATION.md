# TV4 — Face Detection, GUI, Database và tích hợp hệ thống

> **Thư mục:** `src/smartattend/app/` · **Mục config:** `app:` + `face:`
> **Interface phải cài đặt:** `FaceDetector.detect(frame_bgr) -> list[DetectedFace]`; đồng thời **sử dụng** 3 interface còn lại
> **Vai trò phụ:** **trưởng nhóm kỹ thuật**: repo, Drive, hỏi tutor, ghép report, đạo diễn video, nộp bài
> **Mục chấm điểm liên quan:** User Interface (5đ) · tích hợp ảnh hưởng **cả 3 mục kia** · Report 1, 2, 3.5, 4.4, 5 · Innovation (10đ)

> 💡 **Nguyên tắc của TV4:** đừng chờ model thật. Tuần 1–2 xây **toàn bộ app với model giả** (`smartattend.common.dummy`). Khi weights thật đến, chỉ cần đổi `use_dummy_models: false`. Mọi rủi ro tích hợp được phát hiện từ sớm.

---

## 1. Mục tiêu và sản phẩm

| Sản phẩm | Hạn | Bắt buộc? |
|---|---|---|
| Trả lời 3 câu hỏi của tutor; repo, Drive, GPU booking | T3 27/10 | ✅ |
| `MediaPipeFaceDetector` (giao TV2 dùng để tách frame) | **T5 29/10** | ✅ |
| App PyQt5 chạy với **model giả** | CN 1/11 | ✅ |
| Đăng ký + so khớp + SQLite + logic điểm danh | CN 8/11 | ✅ |
| App chạy với **model thật**, FPS ≥ 10 | CN 15/11 | ✅ |
| Innovation: **cảnh báo người lạ + báo cáo điểm danh** | T3 17/11 | ✅ (cá nhân) |
| Kịch bản video; ghép report; nộp bài | 18/11 · 25/11 · 28/11 | ✅ (vai trò phụ) |

**File cần tạo:**
```
src/smartattend/app/
├── main.py           # entry point:  python -m smartattend.app.main
├── detector.py       # MediaPipeFaceDetector(FaceDetector): detect + align + crop to 112
├── models_loader.py  # reads config -> returns real or dummy models (falls back with a warning)
├── tracker.py        # IoU face tracking across frames for per-person smoothing
├── pipeline.py       # runs the 3 models, smoothing, attendance decisions. NO Qt dependency -> testable
├── database.py       # SQLite
├── video_thread.py   # QThread: reads the webcam, runs the pipeline, emits signals to the GUI
├── main_window.py    # main window
├── dialogs.py        # registration dialog
├── alerts.py         # (innovation) unknown-visitor alerts
├── reports.py        # (innovation) CSV/Excel export
└── assets/emotions/  # icons provided by TV3
```

---

## 2. Công việc theo ngày (việc tốn thời gian và rủi ro xếp trước)

### 🟦 Tuần 1 (26/10 → 1/11): ~16 giờ

| Ngày | Việc | Giờ | Ghi chú |
|---|---|---|---|
| **T2 26** | **Gửi email/hỏi tutor 3 câu** (`00_TONG_QUAN_DU_AN.md` mục 8) | 0,5 | 💣 Câu trả lời ảnh hưởng cả plan |
| T2 26 | Repo: mời thành viên, nhánh `dev`, bảo vệ `main`; Drive `SmartAttend/`; Sheet GPU booking | 1,5 | `01_SETUP_MOI_TRUONG.md` mục 3 |
| T2 26 – T3 27 | Setup của mình + **hỗ trợ setup cho cả nhóm** (gọi video, xử lý lỗi) | 3 | Hạn T3 27 |
| T3 27 | Thống nhất **kiểu crop** với TV1 → chỉnh `face.margin` | 0,5 | |
| T4 28 – T5 29 | `detector.py`: MediaPipe + **căn chỉnh theo mắt** + crop 112 (mục 3.1) → **giao TV2** | 4 | ⚠️ TV2 cần vào T5 29 |
| T6 30 | `video_thread.py` + `main_window.py` khung: hiện webcam trong cửa sổ, vẽ khung mặt | 3 | |
| T7 31 | 🎬 **Tham gia buổi quay spoof** · nối model giả vào pipeline | 2 | |
| CN 1/11 | **Demo app khung** (khung mặt + tên "Unknown" + REAL + neutral) · `database.py` schema | 1,5 | Họp nhóm |

### 🟩 Tuần 2 (2/11 → 8/11): ~14 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 2 – T3 3 | **Luồng đăng ký** (mục 3.4): banner "Unknown person", hộp thoại, chụp 8 ảnh có kiểm tra chất lượng | 4 |
| T4 4 | **So khớp** (mục 3.5) + hiển thị tên/điểm số | 2 |
| T5 5 | `tracker.py` + **logic điểm danh** (mục 3.6): REAL liên tục N frame + cooldown | 3 |
| T6 6 | Bảng điều khiển bên phải: tên, badge liveness, icon cảm xúc, danh sách điểm danh hôm nay | 2,5 |
| T7 7 – CN 8 | 🚩 **Mốc 1**: nhận weights từ TV1/TV2/TV3; `models_loader.py`; thử load model thật | 2,5 |

### 🟨 Tuần 3 (9/11 → 15/11): ~15 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 9 – T3 10 | **Tích hợp model thật**, đo FPS và độ trễ từng module (mục 3.7) | 4 |
| T4 11 | Tối ưu FPS; test ngưỡng nhận diện với TV1 (4 người thật) | 3 |
| T4 11 | Thống nhất schema `emotion_log` với TV3 | 0,5 |
| T5 12 – T6 13 | **Innovation:** `alerts.py` + `reports.py` (mục 4) | 4 |
| T7 14 | **Viết nháp report:** Introduction, System Framework (vẽ sơ đồ), 3.5 | 2,5 |
| CN 15 | 🚩 **Mốc 2**: chạy liên tục 10 phút không crash; checklist trong `02_TIMELINE_4_TUAN.md` | 1 |

### 🟥 Tuần 4 (16/11 → 22/11): ~12 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 16 – T3 17 | Tích hợp innovation của TV1, TV2, TV3 vào app; review và merge PR | 4 |
| **T4 18** | 🔒 **Chốt code:** merge `dev` → `main`, tag `v1.0` · **viết kịch bản video** (`04_REPORT_VIDEO_NOP_BAI.md` mục 3) · cập nhật `README.md` hướng dẫn chạy | 3 |
| T5 19 – T6 20 | Đạo diễn **2–3 buổi tập**; chuẩn bị OBS; tổ chức **buổi giảng chéo** | 3 |
| T7 21 | 🎬 **Quay video chính thức**; upload; kiểm tra link | 2 |

### ⬛ Tuần report: ~12 giờ
Ghép group report (T4 25), kiểm tra ≤ 12 trang, định dạng; chuẩn bị file zip source code; **nộp bài T7 28/11 trước 12:00**.

---

## 3. Đặc tả kỹ thuật

### 3.1 Phát hiện và căn chỉnh mặt

```
frame BGR ──► MediaPipe FaceDetection (model_selection=0: close range, < 2 m)
          ──► box + 6 keypoints (2 eyes, nose, mouth, 2 ears)
          ──► rotate so the line between the eyes is horizontal (alignment)
          ──► enlarge the box by face.margin, crop a square
          ──► resize 112×112, BGR → RGB ──► DetectedFace(box, face, score)
```

- **Căn chỉnh rất quan trọng:** ảnh train của TV1 đã được căn chỉnh và crop theo một kiểu nhất định. Ảnh webcam phải giống như vậy, nếu không AUC trên dataset cao mà nhận diện thực tế vẫn kém.
- Lọc bỏ mặt có `score < face.min_confidence` hoặc kích thước quá nhỏ (< 60 px).
- Cách làm: so sánh trực quan 10 ảnh crop từ webcam với 10 ảnh trong dataset của TV1, đặt cạnh nhau.

### 3.2 Kiến trúc thread

```
┌──────────────── VideoThread (QThread) ────────────────┐
│ while running:                                         │
│   frame = cap.read()                                   │
│   faces = detector.detect(frame)                       │
│   results = pipeline.process(frame_idx, faces)         │──signal(QImage, results)──► MainWindow (GUI thread)
└────────────────────────────────────────────────────────┘                           DRAWS only, no inference
```

**Không bao giờ chạy model trong GUI thread.** Giao diện sẽ đơ và có thể crash khi quay video.

### 3.3 Bố cục giao diện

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

### 3.4 Luồng đăng ký (kịch bản "tuyển nhân viên mới")

1. Một mặt REAL không khớp ai trong ≥ 2 giây → hiện banner vàng "Unknown person".
2. Bấm **[Register]** → hộp thoại nhập **Full name** và **Employee ID**.
3. **Chụp 8 ảnh** trong khoảng 3 giây, nhắc người dùng "Turn your head slightly left/right". Mỗi ảnh phải đạt:
   - detector score ≥ 0,8
   - không mờ: phương sai Laplacian > ngưỡng (ví dụ 80)
   - liveness = REAL
4. Embedding mẫu = **trung bình 8 embedding, rồi chuẩn hoá L2 lại**. Lưu cả 8 embedding và bản trung bình.
5. **Kiểm tra trùng:** nếu mẫu mới khớp một nhân viên đã có (≥ ngưỡng) → cảnh báo "Possibly already registered as X".

### 3.5 So khớp

```python
# templates: (N, 512) L2-normalised, loaded from the DB into memory at startup
scores = templates @ emb                 # cosine against all N people in one matrix product
best = scores.argmax()
name = names[best] if scores[best] >= cfg["recognition"]["threshold"] else "Unknown"
```

Dùng `similarity_score` trong `common/metrics.py` nếu `metric = euclidean`, để ngưỡng khớp với kết quả ROC của TV1.

### 3.6 Logic điểm danh

Chỉ ghi điểm danh khi **cùng một track** thoả mãn đồng thời:
- REAL liên tục ≥ `live_frames_required` (8) frame
- Nhận diện cùng một người ở ≥ 5/8 frame gần nhất (bỏ phiếu đa số)
- Người đó chưa được ghi trong `attendance_cooldown_minutes` (30) phút gần nhất
- (Nếu bật innovation của TV2) đã vượt qua thử thách

### 3.7 Database SQLite

```sql
CREATE TABLE IF NOT EXISTS employees (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_code TEXT UNIQUE NOT NULL,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL REFERENCES employees(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,          -- np.float32(512).tobytes()
    is_template INTEGER NOT NULL DEFAULT 0   -- 1 = averaged template used for matching
);
CREATE TABLE IF NOT EXISTS attendance (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id    INTEGER NOT NULL REFERENCES employees(id),
    timestamp      TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    match_score    REAL,
    liveness_score REAL,
    emotion        TEXT
);
CREATE TABLE IF NOT EXISTS emotion_log (          -- innovation TV3
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL REFERENCES employees(id),
    timestamp   TEXT NOT NULL,
    emotion     TEXT NOT NULL,
    confidence  REAL
);
CREATE TABLE IF NOT EXISTS unknown_events (       -- innovation TV4
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    visitor_key   INTEGER NOT NULL,     -- same unknown visitor -> same key (embedding clustering)
    timestamp     TEXT NOT NULL,
    event_type    TEXT NOT NULL,        -- 'unknown' | 'spoof_attempt'
    snapshot_path TEXT
);
```

> **Quyền riêng tư:** DB chỉ lưu **embedding**, không lưu ảnh mặt của nhân viên. Ảnh chỉ được lưu cho sự kiện người lạ (innovation). Ghi điểm này vào report.

### 3.8 Tối ưu FPS (mục tiêu ≥ 10 FPS)

| Kỹ thuật | Tác dụng |
|---|---|
| Đọc webcam ở 640×480 | Detector nhanh hơn rõ rệt |
| Emotion mỗi 3 frame (`every_n_frames`) | Giảm khoảng 2/3 chi phí emotion |
| Embedding: chỉ tính lại khi track mới hoặc mỗi 5 frame | Nhận diện không cần chạy mọi frame |
| `torch.no_grad()` + `model.eval()` + `torch.set_num_threads(4)` | Bắt buộc |
| Chỉ xử lý **mặt lớn nhất** nếu FPS thấp | Phù hợp kịch bản điểm danh từng người |
| (Tuỳ chọn) xuất ONNX + onnxruntime | Nhanh hơn trên CPU |

**Đo và ghi vào report (mục 4.4):**

| Module | ms/frame (máy quay demo) |
|---|---|
| Detection | |
| Liveness | |
| Embedding | |
| Emotion | |
| **Tổng / FPS** | |

---

## 4. Innovation: cảnh báo người lạ và báo cáo điểm danh

**Lý do:** hệ thống điểm danh cơ bản chỉ phục vụ nhân viên. Doanh nghiệp còn cần **an ninh** (ai lạ đang vào văn phòng? ai đang thử gian lận bằng ảnh?) và **dữ liệu dùng được ngay** cho quản lý và bộ phận lương (đi muộn, vắng mặt).

**Phương pháp:**
1. **Gom người lạ theo cụm:** khi gặp mặt REAL không khớp nhân viên nào, so embedding với các *người lạ* đã gặp (cùng ngưỡng). Khớp → cùng `visitor_key`, tăng số lần xuất hiện; không khớp → tạo `visitor_key` mới. Nhờ vậy một người lạ đứng trước camera 1 phút **không** bị tính thành 900 sự kiện.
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

## 5. Phụ thuộc với người khác

| Cần gì | Từ ai | Khi nào |
|---|---|---|
| Kiểu crop của dataset face | TV1 | T3 27/10 |
| Weights + `TorchFaceEmbedder` | TV1 | CN 8/11 |
| Weights + `TorchLivenessChecker` | TV2 | CN 8/11 |
| Weights + `TorchEmotionClassifier` + icon | TV3 | CN 8/11 |
| Ngưỡng nhận diện cuối cùng | TV1 | T4 11/11 |
| Innovation để tích hợp | TV1, TV2, TV3 | T3 17/11 |
| **Giao cho TV2:** `MediaPipeFaceDetector` | → TV2 | **T5 29/10** |

---

## 6. Chuẩn bị phỏng vấn

1. Mô tả luồng xử lý một frame từ webcam đến màn hình.
2. Vì sao phải chạy model trong thread riêng?
3. Căn chỉnh mặt là gì? Vì sao nó ảnh hưởng tới độ chính xác nhận diện?
4. Đăng ký người mới diễn ra thế nào? Vì sao lấy trung bình nhiều embedding?
5. Làm sao tránh ghi điểm danh trùng, hoặc ghi nhầm khi có người giơ ảnh?
6. FPS của hệ thống là bao nhiêu? Đã tối ưu những gì?
7. Hệ thống lưu gì trong database? Vì sao không lưu ảnh khuôn mặt nhân viên?
8. Thuật toán gom cụm người lạ hoạt động thế nào? Hạn chế của nó là gì?
