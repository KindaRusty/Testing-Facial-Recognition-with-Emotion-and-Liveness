# TV1 — Face Recognition (Face Verification)

> **Thư mục:** `src/smartattend/recognition/` · **Weights:** `weights/recognition/` · **Mục config:** `recognition:`
> **Interface phải cài đặt:** `FaceEmbedder.embed(face_rgb_112) -> np.ndarray (512,) float32, chuẩn hoá L2`
> **Vai trò phụ:** quản lý Google Sheet "GPU booking"
> **Mục chấm điểm liên quan:** Face Recognition (5đ) · Report 3.2 + 4.1 · Innovation (10đ)

---

## 1. Mục tiêu và sản phẩm

| Sản phẩm | Hạn | Bắt buộc? |
|---|---|---|
| Model **Softmax** (classification-based) | CN 1/11 | ✅ |
| Model **Triplet** (metric learning, batch-hard) | CN 8/11 | ✅ |
| Model **ArcFace** (phương pháp bổ sung) | T6 13/11 | ➕ (rất nên làm) |
| Bảng AUC **3 loss × 2 metric** + đường ROC chung | CN 15/11 | ✅ |
| Ngưỡng nhận diện cập nhật vào `config.yaml` | CN 15/11 | ✅ |
| `TorchFaceEmbedder` (cài đặt interface) cho TV4 | CN 8/11 | ✅ |
| Innovation: **nhận diện khi đeo khẩu trang** | T3 17/11 | ✅ (cá nhân) |

**File cần tạo:**
```
src/smartattend/recognition/
├── dataset.py        # ImageFolder for classification_data, PKSampler for triplet, verification-pair dataset
├── models.py         # backbone (timm resnet18) + embedding head (512-D)
├── losses.py         # BatchHardTripletLoss, ArcFaceHead
├── train.py          # --loss softmax|triplet|arcface
├── evaluate.py       # ROC/AUC/EER on verification_pairs_val.txt, cosine and euclidean
├── masks.py          # (innovation) synthetic face-mask generation
└── inference.py      # TorchFaceEmbedder(FaceEmbedder)
notebooks/tv1_recognition_*.ipynb
```

---

## 2. Công việc theo ngày (việc tốn thời gian xếp trước)

### 🟦 Tuần 1 (26/10 → 1/11): ~14 giờ

| Ngày | Việc | Giờ | Ghi chú |
|---|---|---|---|
| T2 26 | Setup môi trường (`01_SETUP_MOI_TRUONG.md`); **bắt đầu tải dataset face ngay** | 2,5 | Tải trong lúc setup |
| T3 27 | **Khám phá dữ liệu:** số ID, số ảnh/ID, **kích thước ảnh**, mặt được crop chặt hay rộng; mở 20 ảnh mẫu; đọc `verification_pairs_val.txt` (bao nhiêu cặp, tỉ lệ 1/0) | 2 | ⚠️ **Báo TV4 kiểu crop** để chỉnh `face.margin`. Ảnh webcam phải trông giống ảnh train |
| T3 27 | Zip dataset → upload Drive `SmartAttend/data/face_kaggle.zip`; tạo Kaggle Dataset private (để "Add Input" khi train) | 1 | |
| T4 28 | `dataset.py`: ImageFolder + augmentation; `models.py`: resnet18 + head 512-D | 2,5 | |
| T5 29 | `train.py` cho **Softmax**, chạy thử 1 epoch local/Colab → **gửi job Kaggle train đầy đủ** | 2 | **Job đầu tiên, chạy nền** |
| T6 30 | `evaluate.py`: embed mọi ảnh trong file cặp **một lần** (cache), tính điểm cosine/euclidean, ROC, AUC, EER, TPR@FPR=1% | 2 | Dùng `smartattend.common.metrics.similarity_score` |
| T6 30 | `PKSampler` + `BatchHardTripletLoss` | 1 | |
| T7 31 | 🎬 **Tham gia buổi quay spoof của TV2** | 2 | |
| CN 1/11 | Đánh giá Softmax → AUC đầu tiên; **gửi job Triplet v1**; ghi `experiments.csv` | 1 | Họp nhóm 20:00 |

### 🟩 Tuần 2 (2/11 → 8/11): ~14 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 2 | Phân tích Triplet v1: theo dõi `d(a,p)`, `d(a,n)`, % triplet còn vi phạm margin. Có collapse không? | 2 |
| T3 3 – T4 4 | Chỉnh Triplet (margin, lr, P×K) → gửi 2–3 job song song trên tài khoản TV1 + TV4 | 3 |
| T5 5 | `inference.py`: `TorchFaceEmbedder` + thêm vào `tests/test_interfaces.py` → PR | 2 |
| T6 6 | Bảng AUC 4 dòng (Softmax/Triplet × Cosine/Euclidean); tính accuracy val/test cho Softmax | 2 |
| T7 7 | `ArcFaceHead` trong `losses.py` → gửi job ArcFace | 2,5 |
| CN 8 | 🚩 **Mốc 1**: giao `softmax_best.pth` / `triplet_best.pth` cho TV4; demo AUC | 2,5 |

### 🟨 Tuần 3 (9/11 → 15/11): ~15 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 9 | Đánh giá ArcFace → **bảng đầy đủ 3 × 2**; vẽ 3 đường ROC trên cùng một hình (dùng `plot_style` của TV3) | 2,5 |
| T2 9 – T3 10 | **Innovation:** viết `masks.py`, tạo bộ ảnh khẩu trang tổng hợp (xem mục 4) | 4 |
| T4 11 | **Chọn ngưỡng** (EER hoặc FPR=1%) → cập nhật `config.yaml`; **test với TV4 trên webcam**: 4 người, ngưỡng có hợp lý không? | 2 |
| T5 12 | Gửi job fine-tune với khẩu trang | 1,5 |
| T6 13 – CN 15 | **Viết nháp Methodology 3.2** (công thức 3 loss, siêu tham số, training scheme) | 3 |
| CN 15 | 🚩 **Mốc 2** | 2 |

### 🟥 Tuần 4 (16/11 → 22/11): ~10 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 16 – T3 17 | Đánh giá model khẩu trang (AUC có/không khẩu trang, trước/sau fine-tune); tích hợp vào app với TV4 → PR | 4 |
| T4 18 | 🔒 **Chốt code** | — |
| T5 19 – T6 20 | Tập dượt video; **giảng chéo** phần Recognition (25 phút) | 3 |
| T7 21 | 🎬 Quay video | 2 |
| CN 22 | Nháp Results 4.1 | 1 |

### ⬛ Tuần report: ~10 giờ
Hoàn thiện 3.2 + 4.1 trong group report; individual report (nhấn mạnh innovation khẩu trang).

---

## 3. Đặc tả kỹ thuật (điểm khởi đầu, chỉnh theo kết quả thực tế)

### 3.1 Backbone + embedding (chung cho cả 3 loss)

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
- **Augmentation:** lật ngang, RandomResizedCrop nhẹ (scale 0,85–1), ColorJitter nhẹ. **Không lật dọc** (mặt người không lộn ngược).
- **Test-time:** trung bình embedding của ảnh gốc và ảnh lật ngang. Thường tăng AUC mà không cần train thêm.

### 3.2 Bảng siêu tham số khởi đầu

| | Softmax | Triplet (batch-hard) | ArcFace |
|---|---|---|---|
| Loss | CrossEntropy, label smoothing 0,1 | Batch-hard triplet, **margin 0,3** trên embedding chuẩn hoá L2 | ArcFace **s = 30, m = 0,5** |
| Batch | 256 | **P = 32 ID × K = 4 ảnh = 128** | 256 |
| Optimizer | SGD momentum 0,9, wd 5e-4 | Adam, wd 5e-4 | SGD momentum 0,9, wd 5e-4 |
| Learning rate | 0,1 → cosine | 3e-4 → cosine | 0,1 → cosine |
| Epoch | 20–30 | 30–50 (hội tụ chậm) | 20–30 |
| Mixed precision | ✅ | ✅ | ✅ |
| Embedding dùng khi test | Đầu ra `head` (lớp trước classifier) | Đầu ra `head` | Đầu ra `head` |

### 3.3 Công thức (cho report và phỏng vấn)

- **Triplet:** `L = max(0, d(a,p) − d(a,n) + margin)`. Batch-hard: với mỗi anchor, chọn positive **xa nhất** và negative **gần nhất** trong batch.
- **ArcFace:** `L = −log( e^{s·cos(θ_y + m)} / ( e^{s·cos(θ_y + m)} + Σ_{j≠y} e^{s·cos θ_j} ) )`, trong đó θ là góc giữa embedding và vector trọng số của lớp.

### 3.4 Dấu hiệu Triplet bị collapse và cách xử lý

| Triệu chứng | Nguyên nhân thường gặp | Xử lý |
|---|---|---|
| Loss đứng yên ở đúng giá trị margin | Mọi embedding dồn về một điểm (`d(a,p) ≈ d(a,n) ≈ 0`) | Giảm lr (1e-4); chuẩn hoá L2; thử semi-hard thay hard ở vài epoch đầu |
| AUC thấp hơn ngẫu nhiên lúc đầu | Bình thường ở 1–2 epoch đầu | Chờ thêm; theo dõi % triplet còn vi phạm margin |
| Loss giảm nhưng AUC không tăng | Batch quá ít ID (P nhỏ) | Tăng P, giữ K = 4 |

> Nếu Triplet vẫn thua Softmax/ArcFace: **đó là kết quả hợp lệ và đáng thảo luận**, không phải thất bại. Hãy giải thích vì sao trong report.

### 3.5 Đánh giá

```
Input: verification_pairs_val.txt  (image1, image2, label)
1. Collect the UNIQUE images → embed each once (cache) → far faster than embedding per pair
2. score = similarity_score(e1, e2, metric)   # higher = more similar
3. sklearn.metrics.roc_curve / roc_auc_score
4. EER = point where FPR = 1 − TPR;  TPR @ FPR = 1%
5. Output: results/tables/recognition_auc.csv  +  results/figures/roc_recognition.png
```

**Bảng kết quả cần có trong report:**

| Loss | Metric | AUC | EER | TPR@FPR=1% | Acc val (nếu có) |
|---|---|---|---|---|---|
| Softmax | Cosine | | | | |
| Softmax | Euclidean | | | | |
| Triplet | Cosine | | | | — |
| Triplet | Euclidean | | | | — |
| ArcFace | Cosine | | | | |
| ArcFace | Euclidean | | | | |

---

## 4. Innovation: nhận diện khi đeo khẩu trang

**Lý do:** model chỉ train trên mặt không che sẽ giảm mạnh độ chính xác khi nhân viên đeo khẩu trang (bệnh viện, nhà máy thực phẩm, mùa dịch). Tính năng này giải quyết một **vấn đề thực tế** của hệ thống điểm danh, đúng tiêu chí "significantly enhance the system".

**Phương pháp:**
1. **Tạo khẩu trang tổng hợp** (`masks.py`): chạy MediaPipe Face Mesh **offline** trên ảnh train để lấy landmark mũi, má, cằm → vẽ đa giác che nửa dưới khuôn mặt, màu/hoạ tiết ngẫu nhiên (trắng, xanh y tế, đen, có hoa văn). Không có landmark thì dùng đa giác cố định theo tỉ lệ ảnh đã căn chỉnh.
2. **Fine-tune** model tốt nhất (thường là ArcFace) với augmentation: **50% xác suất** đeo khẩu trang tổng hợp. lr nhỏ (1e-3 → cosine), 5–10 epoch.
3. **Đánh giá:** tạo phiên bản "đeo khẩu trang" của file cặp verification (che một ảnh, hoặc cả hai). So sánh 4 kịch bản:

| Model | AUC không khẩu trang | AUC một ảnh có khẩu trang | AUC cả hai có khẩu trang |
|---|---|---|---|
| ArcFace gốc | | | |
| ArcFace + mask fine-tune | | | |

4. **Demo:** đeo khẩu trang thật trước webcam → vẫn hiện đúng tên.

**Đánh đổi cần thảo luận:** AUC trên mặt không che có giảm nhẹ không? Khẩu trang tổng hợp khác khẩu trang thật thế nào?

---

## 5. Phụ thuộc với người khác

| Cần gì | Từ ai | Khi nào |
|---|---|---|
| Thống nhất kiểu crop (`face.margin`) | TV4 | T3 27/10 |
| Quota GPU tài khoản Kaggle của TV4 | TV4 | Tuần 1–2 |
| `plot_style.py` để vẽ ROC | TV3 | CN 8/11 |
| **Giao cho TV4:** weights + `TorchFaceEmbedder` | → TV4 | CN 8/11 |
| **Giao cho TV4:** ngưỡng cuối cùng | → TV4 | T4 11/11 |

---

## 6. Chuẩn bị phỏng vấn

1. Vì sao lấy embedding ở lớp **trước** softmax mà không dùng đầu ra softmax?
2. Triplet loss hoạt động thế nào? Margin để làm gì? Batch-hard mining là gì và vì sao cần?
3. Vì sao Triplet thường hội tụ chậm hơn Softmax?
4. ArcFace khác Softmax ở đâu? `s` và `m` có ý nghĩa gì?
5. Vì sao Cosine hợp với ArcFace? Với embedding chuẩn hoá L2, Cosine và Euclidean liên hệ thế nào?
6. AUC của nhóm là bao nhiêu? EER là gì? Ngưỡng trong app được chọn ra sao?
7. Đã fine-tune những lớp nào của ResNet-18? Vì sao cách này không vi phạm quy định của đề bài?
8. Model khẩu trang được train thế nào? Đánh giá ra sao? Hạn chế là gì?
9. Nếu công ty có 10.000 nhân viên, việc so khớp sẽ chậm ở đâu và cải thiện thế nào? (Gợi ý: tìm kiếm láng giềng gần đúng, ví dụ FAISS.)
