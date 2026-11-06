# TV3 — Bùi Tiến Hưng: Emotion Recognition

> **Theo Team Agreement:** *"Prepares the emotion dataset, trains and fine-tunes the CNN emotion, and evaluates it with accuracy and a confusion matrix."*
> **Thư mục:** `src/smartattend/emotion/` · **Weights:** `weights/emotion/` · **Mục config:** `emotion:`
> **Interface phải cài đặt:** `EmotionClassifier.predict(face_rgb_112) -> EmotionResult(label, probs(7,))`
> **Vai trò phụ:** **điều phối kiểm thử toàn hệ thống** (việc chung *"joins testing"* trong agreement); viết mục **3.1 Datasets** và **4.5 Limitations & Ethics** của report
> **Mục chấm điểm liên quan:** Emotion Detection (5đ) · Report 3.1 + 3.4 + 4.3 + 4.5 · Innovation (10đ)

---

## 1. Mục tiêu và sản phẩm

| Sản phẩm | Hạn | Bắt buộc? |
|---|---|---|
| Model **mini-Xception** (train từ đầu) | CN 1/11 | ✅ |
| Model **ResNet-18** (fine-tune) | CN 8/11 | ✅ |
| Accuracy, macro-F1, confusion matrix, so sánh 2 model | CN 15/11 | ✅ |
| `TorchEmotionClassifier` (cài đặt interface) cho Kiên | CN 8/11 | ✅ |
| Bộ icon 7 cảm xúc trong `src/smartattend/app/assets/emotions/` | CN 8/11 | ✅ |
| **Kịch bản kiểm thử toàn hệ thống** (test plan) + điều phối buổi kiểm thử Mốc 2 | CN 15/11 | ✅ (vai trò phụ) |
| Nháp report mục **3.1 Datasets** (tổng hợp từ Hùng, Hiếu) + **4.5 Limitations & Ethics** | CN 22/11 | ✅ (vai trò phụ) |
| Innovation: **phân tích xu hướng cảm xúc** | T3 17/11 | ✅ (cá nhân) |

**File cần tạo:**
```
src/smartattend/emotion/
├── dataset.py       # FER-2013 ImageFolder, stratified val split from train, augmentation
├── models.py        # MiniXception, ResNet18Emotion
├── train.py
├── evaluate.py      # accuracy, macro-F1, per-class recall, confusion matrix
├── trends.py        # (innovation) smoothing, statistics, trend charts
└── inference.py     # TorchEmotionClassifier(EmotionClassifier)
src/smartattend/app/assets/emotions/{angry,disgust,fear,happy,sad,surprise,neutral}.png
```

---

## 2. Công việc theo ngày (việc tốn thời gian xếp trước)

### 🟦 Tuần 1 (26/10 → 1/11): ~12 giờ

| Ngày | Việc | Giờ | Ghi chú |
|---|---|---|---|
| T2 26 | Setup môi trường; **tải FER-2013** (khoảng 60 MB, nhanh) | 2,5 | |
| T3 27 | **Khám phá dữ liệu:** số ảnh mỗi lớp (vẽ biểu đồ cột), xem 10 ảnh/lớp, tìm ảnh lỗi (trắng, không có mặt) | 1,5 | Biểu đồ này dùng luôn cho report |
| T3 27 | Zip → Drive + Kaggle Dataset private | 0,5 | |
| T4 28 | `dataset.py`: tách val 10% từ train (stratified, seed 42); augmentation; **class weights** | 2 | |
| T5 29 | `models.py`: MiniXception → **gửi job baseline** | 2 | **Job đầu tiên, chạy nền** |
| T6 30 | `evaluate.py`: accuracy, macro-F1, confusion matrix | 1,5 | |
| T7 31 | 🎬 **Tham gia buổi quay spoof của Hiếu** | 2 | |
| CN 1/11 | Đánh giá baseline; **gửi job ResNet-18 v1**; ghi `experiments.csv` | 1 | Họp nhóm |

### 🟩 Tuần 2 (2/11 → 8/11): ~13 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 2 – T3 3 | Chỉnh ResNet-18: lr phân tầng, augmentation, label smoothing → 2–3 job | 3 |
| T4 4 | **Viết kịch bản kiểm thử toàn hệ thống** (mục 3.5) → gửi nhóm góp ý | 2 |
| T5 5 | `inference.py`: `TorchEmotionClassifier` (RGB 112 → grayscale → resize đúng như lúc train) + thêm vào `tests/` → PR | 2,5 |
| T6 6 | Chuẩn bị icon: **Twemoji** (giấy phép CC-BY 4.0, ghi nguồn trong README) → PNG 72×72, đặt tên theo nhãn | 1,5 |
| T7 7 – CN 8 | 🚩 **Mốc 1**: bảng 2 model; giao weights + icon cho Kiên | 4 |

### 🟨 Tuần 3 (9/11 → 15/11): ~15 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 9 | **Test trên webcam** với cả nhóm: biểu cảm nào hay sai? (Domain gap: ảnh webcam màu và độ phân giải cao, FER-2013 là 48×48 xám) | 2 |
| T3 10 | Chốt model; recall từng lớp; phân tích lớp khó (disgust, fear) | 2 |
| T3 10 – T5 12 | **Innovation:** `trends.py` + bảng `emotion_log` (thống nhất schema với Kiên) + biểu đồ | 5 |
| T6 13 | Nháp mục **3.1 Datasets** (xin thông tin dataset của Hùng, Hiếu) | 1,5 |
| T7 14 | **Viết nháp Methodology 3.4** + dàn ý 4.5 Limitations & Ethics | 3 |
| CN 15 | 🚩 **Mốc 2:** điều phối **buổi kiểm thử toàn hệ thống** (cả nhóm, khoảng 1,5 giờ) theo test plan; ghi lỗi thành thẻ trên GitHub Projects | 1,5 |

### 🟥 Tuần 4 (16/11 → 22/11): ~12 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 16 – T3 17 | Đánh giá innovation (mục 4); tích hợp dashboard vào GUI với Kiên → PR | 4 |
| T4 18 | 🔒 **Chốt code** · chạy lại test plan trên bản `main`; giao hình/bảng Emotion cho Kiên | 2 |
| T5 19 – T6 20 | Tập dượt video (luyện các biểu cảm cho cảnh demo); **giảng chéo** phần Emotion | 3 |
| T7 21 | 🎬 Quay video | 2 |
| CN 22 | Nháp Results 4.3 + 4.5 | 1 |

---

## 3. Đặc tả kỹ thuật

### 3.1 Về FER-2013

- Khoảng **35.900 ảnh** 48×48 grayscale, **7 lớp**: angry, disgust, fear, happy, sad, surprise, neutral.
- **Mất cân bằng nặng:** *disgust* chỉ chiếm khoảng 1,5% (vài trăm ảnh), trong khi *happy* chiếm khoảng 25%.
- **Nhãn khá nhiễu.** Độ chính xác của con người trên FER-2013 chỉ khoảng 65 ± 5% (Goodfellow et al., 2013). Kỳ vọng hợp lý cho model của nhóm là **khoảng 60–72%**. Viết rõ điểm này trong report để người chấm hiểu bối cảnh của con số.
- Thứ tự nhãn phải khớp `EMOTION_LABELS` trong `interfaces.py`: `(angry, disgust, fear, happy, sad, surprise, neutral)`. **Kiểm tra lại thứ tự ImageFolder** (sắp xếp theo bảng chữ cái thì thứ tự khác!) và ánh xạ đúng trong `inference.py`.

### 3.2 Model và siêu tham số khởi đầu

| | **mini-Xception** (baseline) | **ResNet-18** (chính) |
|---|---|---|
| Khởi tạo | Từ đầu (khoảng 60.000 tham số) | ImageNet → **fine-tune toàn bộ** |
| Input | 48×48×1 | 48×48 xám → nhân 3 kênh → **phóng lên 96×96** |
| Loss | CrossEntropy + class weights | CrossEntropy + label smoothing 0,1 (+ class weights) |
| Optimizer | Adam lr 1e-3 | AdamW: **lr 1e-4 cho backbone, 1e-3 cho head** (lr phân tầng) |
| Scheduler | ReduceLROnPlateau | Cosine + warm-up 2 epoch |
| Batch / Epoch | 64 / 50–80 | 128 / 25–30 |
| Augmentation | RandomCrop (padding 4), lật ngang, xoay ±10°, RandomErasing | như bên trái + ColorJitter (độ sáng, tương phản) |
| Accuracy kỳ vọng | khoảng 60–66% | khoảng 65–72% |

### 3.3 Đánh giá

- **Accuracy** và **macro-F1**. Macro-F1 quan trọng vì dữ liệu lệch lớp: accuracy cao vẫn có thể là do đoán "happy" quá nhiều.
- **Recall từng lớp** và **confusion matrix** chuẩn hoá theo hàng. Thường fear ↔ sad và disgust ↔ angry hay bị nhầm. Giải thích điều này trong report.
- Xuất ra `results/tables/emotion_results.csv` và `results/figures/emotion_confusion_{model}.png`.

| Model | Accuracy | Macro-F1 | Recall disgust | Tham số | ms/ảnh (CPU) |
|---|---|---|---|---|---|
| mini-Xception | | | | | |
| ResNet-18 | | | | | |

> Cột **ms/ảnh** giúp biện luận lựa chọn: model chính xác hơn có chạy kịp realtime không?

### 3.4 Khi chạy realtime

- Emotion chạy **cuối pipeline**, chỉ với mặt REAL, và Kiên chỉ gọi **mỗi 3 frame** (`every_n_frames`).
- **Làm mượt xác suất** bằng trung bình động hàm mũ (EMA): `p_t = 0,7·p_{t−1} + 0,3·p_mới`. Nhãn hiển thị = `argmax(p_t)`. Không làm mượt thì icon nhảy liên tục rất khó chịu.
- Chỉ hiển thị nhãn khi xác suất lớn nhất > 0,4; nếu không thì hiện "neutral" hoặc "?".

>**Tài liệu chi tiết:** Đã hoàn thành kịch bản toàn diện tại [`docs/SYSTEM_TEST_PLAN.md`](../SYSTEM_TEST_PLAN.md).

### 3.5 Kịch bản kiểm thử toàn hệ thống (vai trò phụ)

Vẽ biểu đồ bằng `plot_style.py` do Kiên cung cấp (từ T4 4/11). Test plan dùng ở Mốc 2 (CN 15/11) và chạy lại sau khi chốt code (T4 18/11). Mỗi ca ghi **Đạt / Không đạt** và người phụ trách sửa:

| # | Ca kiểm thử | Kết quả mong đợi | Module |
|---|---|---|---|
| 1 | Nhân viên đã đăng ký đứng trước camera | Hiện đúng tên, REAL, ghi điểm danh 1 lần | Hùng, Kiên |
| 2 | Cùng người đứng thêm 2 phút | **Không** ghi điểm danh trùng (cooldown) | Kiên |
| 3 | Người chưa đăng ký | Banner "Unknown person" → đăng ký → nhận diện lại đúng | Hùng, Kiên |
| 4 | Giơ ảnh in A4 của nhân viên | SPOOF, khung đỏ, **không** nhận diện, **không** điểm danh | Hiếu |
| 5 | Giơ điện thoại hiện ảnh/video của nhân viên | SPOOF, như ca 4 | Hiếu |
| 6 | Lần lượt cười, ngạc nhiên, buồn, giận | Icon cảm xúc đổi theo, không nhấp nháy | Hưng |
| 7 | Ánh sáng yếu / ngược sáng | Vẫn phát hiện mặt; ghi lại kết quả liveness | Hùng, Hiếu |
| 8 | 2 người cùng lúc trong khung hình | Không crash; mỗi người một khung | Kiên |
| 9 | Chạy liên tục 10 phút | Không crash, FPS ≥ 10 | Kiên |
| 10 | Mỗi tính năng innovation | Chạy đúng như mô tả trong file của từng người | Cả nhóm |

---

## 4. Innovation: phân tích xu hướng cảm xúc

**Lý do:** đề bài nêu rõ ứng dụng *"workplace sentiment analysis or mental health monitoring"*. Một nhãn cảm xúc tức thời ít giá trị; **xu hướng theo thời gian** mới tạo ra insight cho bộ phận nhân sự (HR), ví dụ nhận ra một nhóm làm việc căng thẳng kéo dài sau đợt deadline.

**Phương pháp:**
1. **Ghi log:** mỗi lần một nhân viên được nhận diện và là REAL → ghi `(employee_id, timestamp, emotion, confidence)` vào bảng `emotion_log`, tối đa 1 bản ghi mỗi 10 giây/người để tránh phình dữ liệu. Thống nhất schema với Kiên. Việc này khả thi vì emotion chạy **sau** recognition trong pipeline.
2. **Làm mượt:** EMA như mục 3.4 trước khi ghi.
3. **Chỉ số tinh thần (Mood Index)** theo ngày = %(happy + surprise) − %(angry + sad + fear + disgust).
4. **Dashboard** (tab riêng trong GUI, nhúng matplotlib vào PyQt5):
   - Biểu đồ đường Mood Index theo ngày (cá nhân và cả công ty)
   - Biểu đồ cột phân bố cảm xúc trong tuần
5. **Cảnh báo nhẹ:** nếu một người có cảm xúc tiêu cực chiếm ưu thế ≥ 3 ngày liên tiếp → gợi ý cho quản lý "check-in" (không chẩn đoán).

**Đánh giá (định lượng):**
- **Độ ổn định:** quay một clip 60 giây, đếm số lần nhãn đổi mỗi giây **trước và sau** làm mượt. Ví dụ: 2,1 → 0,3 lần/giây.
- **Độ trễ phản hồi:** sau khi đổi biểu cảm, mất bao lâu nhãn mới cập nhật? (Đánh đổi giữa độ ổn định và độ nhạy.)
- **Dữ liệu demo:** tạo dữ liệu log mô phỏng 2 tuần cho 4 người để dashboard có nội dung khi quay video. **Ghi rõ trong report đây là dữ liệu mô phỏng.**

**Đạo đức (bắt buộc thảo luận, giúp tăng điểm):** giám sát cảm xúc nhân viên có thể bị lạm dụng. Đề xuất: chỉ hiển thị **số liệu tổng hợp** cho quản lý, nhân viên **tự nguyện tham gia (opt-in)**, không lưu ảnh, tự xoá log sau 30 ngày. Lưu ý thêm: Đạo luật AI của EU (EU AI Act) hạn chế hệ thống nhận diện cảm xúc ở nơi làm việc. Hãy kiểm tra quy định cụ thể và trích dẫn đúng nguồn.

---

## 5. Phụ thuộc với người khác

| Cần gì | Từ ai | Khi nào |
|---|---|---|
| `plot_style.py` | Kiên | T4 4/11 |
| Thống nhất schema bảng `emotion_log` | Kiên | T3 10/11 |
| Thông tin dataset (cho mục 3.1 Datasets) | Hùng, Hiếu | T6 13/11 |
| Cả nhóm có mặt ở buổi kiểm thử Mốc 2 | Cả nhóm | CN 15/11 |
| **Giao cho Kiên:** weights + `TorchEmotionClassifier` + icon | → Kiên | CN 8/11 |
| **Giao cho cả nhóm:** test plan | → Cả nhóm | T4 4/11 |

---

## 6. Chuẩn bị phỏng vấn

1. FER-2013 có đặc điểm gì? Vì sao accuracy khoảng 70% đã là hợp lý?
2. Nhóm xử lý mất cân bằng lớp thế nào? Vì sao dùng macro-F1 bên cạnh accuracy?
3. Vì sao ResNet-18 pre-trained trên ảnh màu ImageNet vẫn dùng được cho ảnh xám 48×48?
4. Learning rate phân tầng là gì? Vì sao backbone cần lr nhỏ hơn head?
5. Những cảm xúc nào hay bị nhầm với nhau? Vì sao?
6. Model hoạt động trên webcam có tốt như trên tập test không? Vì sao?
7. Vì sao cần làm mượt EMA? Hệ số 0,7 ảnh hưởng thế nào?
8. Rủi ro đạo đức của việc nhận diện cảm xúc nơi làm việc là gì? Nhóm giảm thiểu thế nào?
