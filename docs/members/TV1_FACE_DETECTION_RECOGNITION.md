# TV1 — Trương Nam Hùng: Face Detection & Recognition

> **Theo Team Agreement:** *"Handles face detection, face embedding and matching, building the face database, and evaluating recognition accuracy."*
> **Thư mục:** `src/smartattend/detection/` + `src/smartattend/recognition/` · **Weights:** `weights/recognition/` · **Mục config:** `face:` + `recognition:`
> **Interface phải cài đặt:** `FaceDetector.detect(frame_bgr)` và `FaceEmbedder.embed(face_rgb_112)`; cùng với API face database (`enroll` / `identify`)
> **Mục chấm điểm liên quan:** Face Recognition (5đ) · Report 3.2 + 4.1 · Innovation (10đ)

> 💡 **Lợi thế của cách chia này:** cùng một người làm detection **và** recognition, nên cách crop ảnh webcam khớp với ảnh train ngay từ đầu. Đây là nguyên nhân số 1 khiến AUC trên dataset cao mà nhận diện thực tế vẫn kém.

---

## 1. Mục tiêu và sản phẩm

| Sản phẩm | Hạn | Bắt buộc? |
|---|---|---|
| **`MediaPipeFaceDetector`** (phát hiện + căn chỉnh + crop 112). Hiếu cần để tách frame, Kiên cần cho app | **T5 29/10** | ✅ |
| Model **Softmax** (classification-based) | CN 1/11 | ✅ |
| Model **Triplet** (metric learning, batch-hard) | CN 8/11 | ✅ |
| `TorchFaceEmbedder` (cài đặt interface) | CN 8/11 | ✅ |
| **Face database + matching** (`FaceDatabase`: enroll, identify, kiểm tra trùng) | CN 8/11 | ✅ |
| Model **ArcFace** (phương pháp bổ sung) | T6 13/11 | ➕ (rất nên làm) |
| Bảng AUC **3 loss × 2 metric** + đường ROC chung + ngưỡng trong `config.yaml` | CN 15/11 | ✅ |
| Innovation cá nhân (chọn A hoặc B ở mục 5, quyết định ở mốc 1) | T3 17/11 | ✅ (cá nhân) |

**File cần tạo:**
```
src/smartattend/detection/
└── mediapipe_detector.py   # MediaPipeFaceDetector(FaceDetector): detect + eye alignment + crop to 112
src/smartattend/recognition/
├── dataset.py              # ImageFolder for classification_data, PKSampler for triplet, verification-pair dataset
├── models.py               # backbone (timm resnet18) + embedding head (512-D)
├── losses.py               # BatchHardTripletLoss, ArcFaceHead
├── train.py                # --loss softmax|triplet|arcface
├── evaluate.py             # ROC/AUC/EER on verification_pairs_val.txt, cosine and euclidean
├── inference.py            # TorchFaceEmbedder(FaceEmbedder)
├── face_db.py              # FaceDatabase: employees + embeddings tables, enroll(), identify(), duplicate check
└── masks.py                # (innovation A) synthetic face-mask generation
notebooks/tv1_recognition_*.ipynb
```

---

## 2. Công việc theo ngày (việc người khác đang chờ và việc tốn thời gian xếp trước)

### 🟦 Tuần 1 (26/10 → 1/11): ~17 giờ

| Ngày | Việc | Giờ | Ghi chú |
|---|---|---|---|
| T2 26 | Setup môi trường; **chấp nhận luật competition trên Kaggle**, rồi `bash scripts/download_data.sh face` | 2,5 | Dataset là **competition**, chưa chấp nhận luật sẽ bị lỗi 403 |
| T3 27 | **Khám phá dữ liệu:** chạy `python scripts/inspect_face_dataset.py` (số ID, số ảnh/ID, **độ phân giải**, đường dẫn hỏng trong file cặp, file cặp nào có nhãn); mở 20 ảnh mẫu xem mặt được crop chặt hay rộng | 2 | Quyết định `face.margin` và `recognition.input_size` từ đây (mục 3.0) |
| T3 27 | Zip dataset → Drive `SmartAttend/data/face_kaggle.zip`; tạo Kaggle Dataset private | 1 | |
| T4 28 | `dataset.py` + `models.py` → chạy thử 1 epoch → **gửi job Softmax trên Kaggle** | 3 | **Job đầu tiên, chạy nền** trong lúc làm detector |
| T4 28 – T5 29 | **`mediapipe_detector.py`** (mục 3.1): so sánh 10 ảnh crop từ webcam với 10 ảnh dataset, đặt cạnh nhau → chỉnh margin → **giao Hiếu + Kiên** | 4 | ⚠️ **Hiếu cần vào T5 29** để tách frame sau buổi quay |
| T6 30 | `evaluate.py`: embed mọi ảnh trong file cặp **một lần** (cache), cosine/euclidean, ROC, AUC, EER, TPR@FPR=1% | 2 | Dùng `smartattend.common.metrics.similarity_score` |
| T7 31 | 🎬 **Tham gia buổi quay spoof của Hiếu** | 2 | |
| CN 1/11 | Đánh giá Softmax → AUC đầu tiên; `PKSampler` + `BatchHardTripletLoss` → **gửi job Triplet v1** | 1,5 | Họp nhóm 20:00 |

### 🟩 Tuần 2 (2/11 → 8/11): ~16 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 2 | Phân tích Triplet v1: `d(a,p)`, `d(a,n)`, % triplet còn vi phạm margin. Có collapse không? | 2 |
| T3 3 | Chỉnh Triplet (margin, lr, P×K) → gửi 2–3 job song song (quota của Hùng + Kiên) | 2 |
| T4 4 – T5 5 | **`face_db.py`** (mục 3.5): schema `employees` + `embeddings`, `enroll()` lấy trung bình mẫu, `identify()`, kiểm tra trùng; unit test với `DummyEmbedder` → **giao Kiên** API | 5 |
| T6 6 | `inference.py`: `TorchFaceEmbedder` + thêm vào `tests/test_interfaces.py` → PR | 2 |
| T7 7 | Bảng AUC 4 dòng; accuracy val/test cho Softmax; `ArcFaceHead` → gửi job ArcFace | 3 |
| CN 8 | 🚩 **Mốc 1**: giao weights cho Kiên; demo AUC; **chọn innovation A hay B** | 2 |

### 🟨 Tuần 3 (9/11 → 15/11): ~15 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 9 | Đánh giá ArcFace → **bảng đầy đủ 3 × 2**; vẽ 3 đường ROC trên cùng một hình (theo `plot_style` của Kiên) | 2,5 |
| T3 10 | **Chọn ngưỡng** (EER hoặc FPR=1%) → `config.yaml`; **test cùng Kiên trên webcam** với 4 người thật | 2 |
| T3 10 – T6 13 | **Innovation** (mục 5) | 6 |
| T7 14 – CN 15 | **Viết nháp Methodology 3.2** (detection + căn chỉnh, 3 loss, siêu tham số, face database, chọn ngưỡng) | 3,5 |
| CN 15 | 🚩 **Mốc 2** | 1 |

### 🟥 Tuần 4 (16/11 → 22/11): ~10 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 16 – T3 17 | Đánh giá innovation; tích hợp vào app với Kiên → PR | 4 |
| T4 18 | 🔒 **Chốt code** | — |
| T5 19 – T6 20 | Tập dượt video; **giảng chéo** phần Detection & Recognition (25 phút) | 3 |
| T7 21 | 🎬 Quay video | 2 |
| CN 22 | Nháp Results 4.1 | 1 |

### ⬛ Tuần report: ~10 giờ
Hoàn thiện 3.2 + 4.1 trong group report; individual report.

---

## 3. Đặc tả kỹ thuật (điểm khởi đầu, chỉnh theo kết quả thực tế)

### 3.0 Dataset: Kaggle competition `11-785-fall-20-homework-2-part-2` (CMU 11-785, Fall 2020)

Các con số dưới đây phải xác nhận bằng `inspect_face_dataset.py`, **không** lấy từ trí nhớ hay bài viết trên mạng (mỗi học kỳ CMU dùng dataset khác nhau).

| Cần kiểm tra | Ảnh hưởng tới | Làm gì |
|---|---|---|
| **Độ phân giải ảnh** (ảnh nhỏ, ví dụ 64×64, hay 112×112) | Input của model, tốc độ train, cách crop webcam | Đặt `recognition.input_size` = độ phân giải gốc. Ảnh nhỏ thì bỏ maxpool của ResNet (mục 3.2) thay vì phóng to ảnh (phóng to làm train chậm hơn nhiều mà không thêm thông tin). Trong `inference.py`, thu nhỏ ảnh crop 112×112 từ webcam về đúng kích thước này |
| **Cách crop** (chặt hay rộng, đã căn chỉnh chưa) | Detector | Chỉnh `face.margin` cho ảnh webcam trông giống ảnh train |
| **val/test có cùng ID với train không** | Cách đánh giá | Thường là có (closed-set): chỉ dùng để tính **classification accuracy** cho Softmax/ArcFace. Triplet không dùng val/test |
| **`verification_pairs_test.txt` có nhãn không** | Tính AUC | Nếu không có nhãn thì **chỉ tính AUC trên `verification_pairs_val.txt`**, đúng như đề yêu cầu |
| **Đường dẫn trong file cặp** | Script đánh giá | Script báo số đường dẫn không tìm thấy; phải bằng 0 trước khi tính AUC |

**Tránh "học tủ" trên tập đánh giá:** `verification_pairs_val.txt` là thước đo cuối cùng trong report. Nếu dùng chính file này để chọn epoch, chọn siêu tham số **và** báo cáo AUC, con số sẽ đẹp hơn thực tế. Cách làm:
- **Chọn epoch và siêu tham số:** dùng một file cặp phụ, tự tạo từ `val_data` (cặp cùng ID = 1, khác ID = 0, cân bằng 50/50, seed cố định).
- **Báo cáo AUC cuối cùng và chọn ngưỡng:** dùng `verification_pairs_val.txt`. Ghi rõ cách làm này trong report.

**Domain gap với webcam:** ảnh trong dataset khác ảnh webcam (độ phân giải, ánh sáng, nguồn ảnh). AUC trên dataset cao chưa chắc nhận diện tốt trên webcam. Vì vậy vẫn phải **test webcam với 4 thành viên** (mục 3.4) và chọn ngưỡng cuối cùng từ cả hai nguồn.

**Train trên Kaggle Notebook:** bấm *Add Input → Competitions* → chọn competition này. Dữ liệu nằm sẵn ở `/kaggle/input/11-785-fall-20-homework-2-part-2/`, không cần tải hay zip lên Drive.


### 3.1 Face detection và căn chỉnh

```
frame BGR ──► MediaPipe FaceDetection (model_selection=0: close range, < 2 m)
          ──► box + 6 keypoints (2 eyes, nose, mouth, 2 ears)
          ──► rotate so the line between the eyes is horizontal (alignment)
          ──► enlarge the box by face.margin, crop a square
          ──► resize 112×112, BGR → RGB ──► DetectedFace(box, face, score)
```

- Lọc bỏ mặt có `score < face.min_confidence` hoặc cạnh nhỏ hơn 60 px.
- **Kiểm chứng căn chỉnh:** đặt 10 ảnh crop từ webcam cạnh 10 ảnh của dataset. Tỉ lệ khuôn mặt, vị trí mắt và độ rộng viền phải trông giống nhau. Lưu ảnh so sánh này vào `results/figures/`; nó là bằng chứng tốt cho report.
- ⚠️ MediaPipe chỉ dùng khi tutor đồng ý (`00_TONG_QUAN_DU_AN.md` mục 8). Nếu không được dùng, báo Kiên ngay để điều chỉnh plan.

### 3.2 Backbone + embedding (chung cho cả 3 loss)

```python
import timm, torch.nn as nn

class EmbeddingNet(nn.Module):
    def __init__(self, emb_dim=512):
        super().__init__()
        self.backbone = timm.create_model("resnet18", pretrained=True, num_classes=0)  # ImageNet init -> fine-tune ALL layers
        self.head = nn.Sequential(nn.Linear(512, emb_dim), nn.BatchNorm1d(emb_dim))
    def forward(self, x):
        return self.head(self.backbone(x))      # not normalised here; L2-normalise in the loss / at inference
```

- **Ảnh nhỏ (ví dụ 64×64):** stem của ResNet (conv stride 2 + maxpool) giảm kích thước quá nhanh. Có hai cách: phóng ảnh lên 112, hoặc bỏ maxpool (`backbone.maxpool = nn.Identity()`). So sánh nhanh 1 epoch rồi chọn.
- **Augmentation:** lật ngang, RandomResizedCrop nhẹ (scale 0,85–1), ColorJitter nhẹ. **Không lật dọc**.
- **Test-time:** trung bình embedding của ảnh gốc và ảnh lật ngang. Thường tăng AUC mà không cần train thêm.

### 3.3 Bảng siêu tham số khởi đầu

| | Softmax | Triplet (batch-hard) | ArcFace |
|---|---|---|---|
| Loss | CrossEntropy, label smoothing 0,1 | Batch-hard triplet, **margin 0,3** trên embedding chuẩn hoá L2 | ArcFace **s = 30, m = 0,5** |
| Batch | 256 | **P = 32 ID × K = 4 ảnh = 128** | 256 |
| Optimizer | SGD momentum 0,9, wd 5e-4 | Adam, wd 5e-4 | SGD momentum 0,9, wd 5e-4 |
| Learning rate | 0,1 → cosine | 3e-4 → cosine | 0,1 → cosine |
| Epoch | 20–30 | 30–50 (hội tụ chậm) | 20–30 |
| Mixed precision | ✅ | ✅ | ✅ |
| Embedding dùng khi test | Đầu ra `head` (lớp trước classifier) | Đầu ra `head` | Đầu ra `head` |

**Công thức (cho report và phỏng vấn):**
- **Triplet:** `L = max(0, d(a,p) − d(a,n) + margin)`. Batch-hard: với mỗi anchor, chọn positive **xa nhất** và negative **gần nhất** trong batch.
- **ArcFace:** `L = −log( e^{s·cos(θ_y + m)} / ( e^{s·cos(θ_y + m)} + Σ_{j≠y} e^{s·cos θ_j} ) )`, θ là góc giữa embedding và vector trọng số của lớp.

**Triplet bị collapse:**

| Triệu chứng | Nguyên nhân thường gặp | Xử lý |
|---|---|---|
| Loss đứng yên ở đúng giá trị margin | Mọi embedding dồn về một điểm | Giảm lr (1e-4); chuẩn hoá L2; semi-hard thay hard ở vài epoch đầu |
| AUC thấp lúc đầu | Bình thường ở 1–2 epoch đầu | Chờ thêm; theo dõi % triplet vi phạm margin |
| Loss giảm nhưng AUC không tăng | Batch quá ít ID | Tăng P, giữ K = 4 |

> Nếu Triplet vẫn thua Softmax/ArcFace: **đó là kết quả hợp lệ và đáng thảo luận**, không phải thất bại.

### 3.4 Đánh giá recognition accuracy

```
Input: verification_pairs_val.txt  (image1, image2, label)
1. Collect the UNIQUE images → embed each once (cache) → far faster than embedding per pair
2. score = similarity_score(e1, e2, metric)   # higher = more similar
3. sklearn.metrics.roc_curve / roc_auc_score
4. EER = point where FPR = 1 − TPR;  TPR @ FPR = 1%
5. Output: results/tables/recognition_auc.csv  +  results/figures/roc_recognition.png
   (use `--figure-name roc_<model>.png` to retain separate plots for later models)
```

| Loss | Metric | AUC | EER | TPR@FPR=1% | Acc val (nếu có) |
|---|---|---|---|---|---|
| Softmax | Cosine | | | | |
| Softmax | Euclidean | | | | |
| Triplet | Cosine | | | | — |
| Triplet | Euclidean | | | | — |
| ArcFace | Cosine | | | | |
| ArcFace | Euclidean | | | | |

**Thêm đánh giá trên webcam** (làm cùng Kiên, T3 10/11): 4 người × 20 lần → tỉ lệ nhận đúng, tỉ lệ nhận nhầm người khác, tỉ lệ người lạ bị nhận nhầm thành nhân viên.

### 3.5 Face database và matching

Hùng sở hữu **phần dữ liệu khuôn mặt** của database SQLite. Kiên sở hữu phần điểm danh và log (xem `TV4_LEADER_INTEGRATION.md`). Hai phần dùng chung một file `app_data/smartattend.db`.

```sql
CREATE TABLE IF NOT EXISTS employees (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_code TEXT UNIQUE NOT NULL,
    name          TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL REFERENCES employees(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,                -- np.float32(512).tobytes()
    is_template INTEGER NOT NULL DEFAULT 0    -- 1 = averaged template used for matching
);
```

**API giao cho Kiên:**

```python
class FaceDatabase:
    def __init__(self, db_path, metric="cosine", threshold=0.45): ...
    def enroll(self, employee_code: str, name: str, embeddings: list[np.ndarray]) -> int:
        """Store all samples plus their re-normalised mean as the matching template."""
    def identify(self, embedding: np.ndarray) -> tuple[str | None, float]:
        """Return (employee_code, score) of the best match, or (None, score) below the threshold."""
    def find_duplicate(self, embeddings: list[np.ndarray]) -> str | None:
        """Return the code of an existing employee that already matches, if any."""
```

- Nạp mọi template vào RAM khi khởi động. `identify()` chỉ cần **một phép nhân ma trận** `templates @ emb` cho cả N người.
- Dùng `similarity_score()` của `common/metrics.py`, để ngưỡng trong app khớp đúng với ngưỡng chọn từ ROC.
- **Quyền riêng tư:** chỉ lưu embedding, không lưu ảnh khuôn mặt. Ghi điểm này vào report.

---

## 4. Lưu ý về khối lượng công việc

Theo agreement, Hùng phụ trách 4 mảng (detection, embedding/matching, face database, đánh giá), nên khối lượng **cao nhất nhóm: khoảng 68 giờ nếu chọn innovation B, khoảng 74 giờ nếu chọn A**. Plan bù lại bằng cách:
- Chuyển việc quản lý GPU booking sang Kiên.
- Cho Hùng dùng quota Kaggle của Kiên trong tuần 1–2.
- Để Hùng **chọn innovation nhẹ hơn (B)** nếu tiến độ chậm.

---

## 5. Innovation cá nhân: chọn A hoặc B ở mốc 1 (CN 8/11)

| | **A. Nhận diện khi đeo khẩu trang** | **B. Tự cập nhật template (adaptive template update)** |
|---|---|---|
| Ý tưởng | Fine-tune model với ảnh khẩu trang tổng hợp để nhân viên đeo khẩu trang vẫn điểm danh được | Mỗi lần nhận diện chắc chắn (score cao + REAL), cập nhật template bằng trung bình động. Hệ thống tự thích nghi khi nhân viên đổi kiểu tóc, đeo kính, già đi |
| Có train model? | ✅ Có | Phương pháp (không train) |
| Độ khó / thời gian | ★★★★ / ~12 giờ | ★★ / ~6 giờ |
| Chọn khi | Mốc 1 đạt đúng hạn | Triplet hoặc face database bị trễ |

**A, phương pháp:**
1. `masks.py` vẽ đa giác tổng hợp che nửa dưới crop đã căn chỉnh; vị trí được jitter nhẹ và màu khẩu trang được chọn ngẫu nhiên. Với ảnh nhỏ 64×64, dùng đa giác cố định theo tỉ lệ thay vì dựa vào Face Mesh.
2. Fine-tune Triplet v4 với **50% xác suất** đeo khẩu trang tổng hợp:
   ```powershell
   python -m smartattend.recognition.train --loss triplet --run-name triplet_v4_masked `
     --init-weights weights/recognition/triplet_v4_best.pth --mask-prob 0.5 `
     --lr 1e-3 --margin 0.2 --epochs 5 --remove-maxpool `
     --dev-pairs data/processed/dev_pairs_val.txt
   ```
3. So sánh baseline và fine-tuned model trên cùng các verification pairs; one-mask AUC tính cả hai hướng che:
   ```powershell
   python -m smartattend.recognition.evaluate_masked `
     --weights weights/recognition/triplet_v4_best.pth weights/recognition/triplet_v4_masked_best.pth
   ```
   Kết quả được ghi vào `results/tables/masked_auc.csv`.
   Chỉ đổi `recognition.weights` sang checkpoint mới sau khi đã xem bảng và xác nhận model sau fine-tuning phù hợp; ứng dụng nạp model từ cấu hình này.

| Model | AUC không khẩu trang | AUC một ảnh có khẩu trang | AUC cả hai có khẩu trang |
|---|---|---|---|
| Model gốc | | | |
| Model + mask fine-tune | | | |

**B, phương pháp:** `template ← normalize(0,9·template + 0,1·emb_mới)`, chỉ khi score ≥ ngưỡng + 0,1 và liveness REAL (tránh "đầu độc" template). Đánh giá bằng cách mô phỏng thay đổi ngoại hình (đội mũ, đeo kính, đổi ánh sáng): đo score trung bình **trước và sau** 20 lần cập nhật.

---

## 6. Phụ thuộc với người khác

| Cần gì | Từ ai | Khi nào |
|---|---|---|
| Quota GPU tài khoản Kaggle của Kiên | Kiên | Tuần 1–2 |
| Câu trả lời của tutor về MediaPipe | Kiên | T3 27/10 |
| `plot_style.py` để vẽ ROC | Kiên | T4 4/11 |
| **Giao cho Hiếu và Kiên:** `MediaPipeFaceDetector` | → Hiếu, Kiên | **T5 29/10** |
| **Giao cho Kiên:** API `FaceDatabase` | → Kiên | T5 5/11 |
| **Giao cho Kiên:** weights + `TorchFaceEmbedder` | → Kiên | CN 8/11 |
| **Giao cho Kiên:** ngưỡng cuối cùng | → Kiên | T3 10/11 |

---

## 7. Chuẩn bị phỏng vấn

1. Face detection khác face recognition thế nào? Vì sao cần căn chỉnh mặt trước khi tạo embedding?
2. Vì sao lấy embedding ở lớp **trước** softmax mà không dùng đầu ra softmax?
3. Triplet loss hoạt động thế nào? Margin để làm gì? Batch-hard mining là gì và vì sao cần?
4. ArcFace khác Softmax ở đâu? `s` và `m` có ý nghĩa gì?
5. Với embedding chuẩn hoá L2, Cosine và Euclidean liên hệ thế nào? Nhóm chọn thước đo nào, vì sao?
6. AUC của nhóm là bao nhiêu? EER là gì? Ngưỡng trong app được chọn ra sao?
7. Face database lưu gì? Đăng ký người mới diễn ra thế nào? Vì sao lấy trung bình nhiều embedding?
8. Đã fine-tune những lớp nào của ResNet-18? Vì sao cách này không vi phạm quy định của đề bài?
9. Nếu công ty có 10.000 nhân viên, việc so khớp sẽ chậm ở đâu và cải thiện thế nào? (Gợi ý: tìm kiếm láng giềng gần đúng, ví dụ FAISS.)
