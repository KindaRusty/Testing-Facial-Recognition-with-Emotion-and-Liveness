# TV2 — Nguyễn Hữu Hiếu: Liveness Detection (Anti-Spoofing)

> **Theo Team Agreement:** *"Builds the liveness check, and tests it against printed-photo and screen-replay attacks."*

> **Thư mục:** `src/smartattend/liveness/` · **Weights:** `weights/liveness/` · **Mục config:** `liveness:`
> **Interface phải cài đặt:** `LivenessChecker.check(face_rgb_112) -> LivenessResult(is_real, score)`, score là **xác suất mặt THẬT**
> **Vai trò phụ:** điều phối buổi tự quay dữ liệu; phụ trách đạo đức và form đồng ý
> **Mục chấm điểm liên quan:** Anti-Spoofing (5đ) · Report 3.3 + 4.2 (+ cung cấp thông tin dataset cho mục 3.1 của Hưng) · Innovation (10đ)

> ⚠️ **Module rủi ro nhất của dự án.** Model có thể đạt độ chính xác rất cao trên dataset, nhưng **thất bại trên webcam** vì khác camera và ánh sáng (domain gap). Đó là lý do việc **tự quay dữ liệu** được xếp lên tuần 1.

---

## 1. Mục tiêu và sản phẩm

| Sản phẩm | Hạn | Bắt buộc? |
|---|---|---|
| Dataset công khai đã tải + bộ dữ liệu **tự quay** | CN 1/11 | ✅ |
| Model **MobileNetV3** (fine-tune) | CN 8/11 | ✅ |
| Model **CNN nhỏ tự thiết kế** để so sánh | T5 12/11 | ✅ |
| Bảng APCER / BPCER / ACER + test webcam theo điều kiện | CN 15/11 | ✅ |
| `TorchLivenessChecker` (cài đặt interface) cho Kiên | CN 8/11 | ✅ |
| Innovation: **liveness thử thách** (chớp mắt / quay đầu) | T3 17/11 | ✅ (cá nhân) |

**File cần tạo:**
```
src/smartattend/liveness/
├── extract_frames.py   # self-recorded video -> frames -> Hùng's detector -> 112×112 faces -> data/processed/spoof/
├── dataset.py          # merges public + self-collected data; train/val split BY PERSON
├── models.py           # mobilenetv3 (timm) + SmallCNN
├── train.py
├── evaluate.py         # APCER/BPCER/ACER/AUC, broken down by attack type
├── challenge.py        # (innovation) EAR, blink and head-turn detection
└── inference.py        # TorchLivenessChecker(LivenessChecker) + temporal smoothing
```

---

## 2. Công việc theo ngày (việc tốn thời gian xếp trước)

### 🟦 Tuần 1 (26/10 → 1/11): ~15 giờ. Tuần quan trọng nhất của Hiếu

| Ngày | Việc | Giờ | Ghi chú |
|---|---|---|---|
| T2 26 | Setup môi trường. **Chọn dataset công khai (mục 3.1) và bắt đầu tải NGAY** | 2,5 | Tải chạy nền vài giờ |
| T2 26 | Nhắn nhóm **chốt lịch buổi quay T7 31/10** (2 giờ, cả 4 người) | 0,25 | 👥 Chốt sớm kẻo khó xếp lịch |
| T3 27 | Viết **kịch bản quay** (mục 3.2) + **form đồng ý** (mục 3.4), gửi nhóm | 2 | |
| T4 28 | Chuẩn bị đạo cụ: chụp ảnh chân dung 4 người → **in màu A4** (2 bản/người); kiểm tra điện thoại, tablet/laptop thứ hai để phát ảnh/video | 1,5 | In ở thư viện hoặc tiệm in |
| T5 29 | Viết `extract_frames.py` (dùng `FaceDetector` của Hùng; nếu chưa có thì gọi MediaPipe trực tiếp) | 2,5 | Hùng giao detector T5 29 |
| T6 30 | Khám phá dataset công khai: số ảnh real/spoof, loại tấn công; viết `dataset.py` | 2 | |
| **T7 31** | 🎬 **BUỔI QUAY DỮ LIỆU** (2 giờ): làm theo checklist mục 3.2; thu form đồng ý | 3 | Kiểm tra file sau **mỗi** người quay |
| CN 1/11 | Tách frame → `data/processed/spoof/`; **chia train/val theo người**; upload Drive | 1,5 | Họp nhóm: báo số lượng ảnh |

### 🟩 Tuần 2 (2/11 → 8/11): ~13 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 2 – T3 3 | `models.py` + `train.py` → **gửi job MobileNetV3 v1** (công khai + tự quay) | 3,5 |
| T4 4 | `evaluate.py`: APCER/BPCER/ACER/AUC, chia theo loại tấn công (in / điện thoại / màn hình) | 2,5 |
| T5 5 | **Thí nghiệm domain gap:** train chỉ trên dữ liệu công khai → test trên dữ liệu tự quay. Kết quả này rất có giá trị cho phần Discussion | 2 |
| T6 6 | `inference.py`: `TorchLivenessChecker` + làm mượt; thêm vào `tests/` → PR | 2,5 |
| T7 7 – CN 8 | 🚩 **Mốc 1**: test thô trên webcam (ảnh điện thoại có bị chặn không?); giao weights cho Kiên | 2,5 |

### 🟨 Tuần 3 (9/11 → 15/11): ~14 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 9 – T3 10 | **Test webcam có hệ thống** (mục 3.6): 4 người × 3 ánh sáng × 4 loại (thật, in, điện thoại, màn hình). Chỉnh `threshold`, `smooth_window` | 4 |
| T3 10 | Nếu kém: **quay bổ sung** đúng điều kiện bị lỗi → train lại v2 | (2) |
| T4 11 | Train **SmallCNN** để so sánh → bảng 2 model | 2 |
| T4 11 – T5 12 | **Innovation:** `challenge.py` (EAR + chớp mắt + quay đầu) | 4 |
| T6 13 – CN 15 | **Viết nháp Methodology 3.3**; gửi Hưng thông tin dataset và giao thức tự quay cho mục 3.1 | 3 |
| CN 15 | 🚩 **Mốc 2** | 1 |

### 🟥 Tuần 4 (16/11 → 22/11): ~10 giờ

| Ngày | Việc | Giờ |
|---|---|---|
| T2 16 – T3 17 | Đánh giá thử thách (mục 4); tích hợp vào GUI với Kiên → PR | 4 |
| T4 18 | 🔒 **Chốt code** | — |
| T5 19 – T6 20 | Tập dượt video (chuẩn bị đạo cụ cho cảnh demo spoof); **giảng chéo** phần Anti-spoofing | 3 |
| T7 21 | 🎬 Quay video | 2 |
| CN 22 | Nháp Results 4.2 | 1 |

---

## 3. Đặc tả kỹ thuật

### 3.1 Chọn dataset công khai

| Dataset | Ưu điểm | Nhược điểm | Khuyến nghị |
|---|---|---|---|
| **CelebA-Spoof** | Rất đa dạng (khoảng 10.000 người), nhiều loại tấn công | **Rất nặng** (hàng chục GB) | ✅ Chỉ dùng **một phần** (tìm bản subset trên Kaggle) |
| **LCC-FASD** | Vừa phải, có trên Kaggle | Ít đa dạng hơn | ✅ Phương án thay thế tốt |
| NUAA Photograph Imposter | Nhỏ, tải nhanh | Cũ, ảnh chất lượng thấp, chỉ có tấn công bằng ảnh in | Chỉ dùng thử nhanh |
| Replay-Attack / OULU-NPU | Chuẩn học thuật | **Phải gửi đơn xin quyền**, không kịp trong 5 tuần | ❌ |

> Trước khi dùng, kiểm tra **giấy phép (license)** của dataset và ghi nguồn trong report.

### 3.2 Kịch bản buổi quay (T7 31/10, khoảng 2 giờ)

**Thiết bị:** laptop sẽ dùng quay video demo (**bắt buộc**, để model quen camera này) + 1 laptop khác (tăng đa dạng), điện thoại, tablet hoặc laptop phát ảnh/video, ảnh in A4, đèn bàn.

**Mỗi người quay (mỗi clip 10–15 giây, 30 fps):**

| Loại | Cách thực hiện | Nhãn |
|---|---|---|
| `live` | Nhìn camera, nói chuyện, quay đầu nhẹ, có/không đeo kính | REAL |
| `print` | Cầm ảnh in A4: để phẳng, cong nhẹ, di chuyển chậm, nghiêng | SPOOF |
| `phone` | Ảnh trên điện thoại, độ sáng tối đa, di chuyển nhẹ | SPOOF |
| `screen` | Ảnh **và** video của người đó phát trên laptop/tablet | SPOOF |

**Điều kiện:** 3 kiểu ánh sáng (`bright` chiếu trước mặt · `dim` phòng tối · `back` ngược sáng) × 2 khoảng cách (`near` khoảng 40 cm · `far` khoảng 80 cm).

→ Mỗi người: 4 loại × 3 ánh sáng × 2 khoảng cách = **24 clip** (khoảng 6 phút quay). Cả nhóm 96 clip. Tách 1 frame/5 frame → khoảng **7.000 ảnh mặt**.

**Đặt tên file:** `p{01-04}_{live|print|phone|screen}_{bright|dim|back}_{near|far}_{cam1|cam2}.mp4`
Ví dụ: `p02_phone_dim_near_cam1.mp4`

**Checklist trong buổi quay:**
- [ ] Thu form đồng ý của cả 4 người **trước khi quay**
- [ ] Sau mỗi người: mở lại 2–3 clip ngẫu nhiên để kiểm tra (có mặt không, có bị mờ không)
- [ ] Copy ngay lên Drive `SmartAttend/data/spoof_selfcollected/`

### 3.3 Chia dữ liệu: **theo người**, không theo ảnh

❌ **Sai:** trộn mọi frame rồi chia ngẫu nhiên 80/20. Các frame liên tiếp gần như giống hệt nhau, nên val accuracy sẽ cao giả tạo (data leakage).

✅ **Đúng:** 3 người làm train, 1 người làm val. Tốt hơn nữa là **leave-one-person-out** (4 lượt, lấy trung bình), nếu có thời gian.

### 3.4 Form đồng ý (mẫu)

> *Tôi, [họ tên], đồng ý cho nhóm [tên nhóm], môn COS30082, quay video khuôn mặt của tôi để train và đánh giá model chống giả mạo. Dữ liệu chỉ được lưu trong Google Drive riêng của nhóm, không công khai, và sẽ bị xoá sau khi môn học kết thúc. Tôi có thể rút lại sự đồng ý bất cứ lúc nào.*
> *Chữ ký: ……… Ngày: ………*

### 3.5 Model và siêu tham số khởi đầu

| | **MobileNetV3** (chính) | **SmallCNN** (so sánh) |
|---|---|---|
| Kiến trúc | `timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=2)`, fine-tune toàn bộ | 4 khối Conv-BN-ReLU-MaxPool (32→64→128→256) + GAP + FC, train từ đầu |
| Input | 112×112 RGB | 112×112 RGB |
| Loss | CrossEntropy có class weights (nếu lệch real/spoof) | như bên trái |
| Optimizer | AdamW, lr 3e-4, wd 1e-4, cosine | AdamW, lr 1e-3 |
| Batch / Epoch | 64 / 15–20 | 64 / 30 |
| Augmentation | ColorJitter (độ sáng, tương phản), Gaussian blur nhẹ, nén JPEG ngẫu nhiên, lật ngang | như bên trái |

> **Lưu ý augmentation:** đừng làm mờ hay giảm độ phân giải quá mạnh. Dấu hiệu của tấn công màn hình (vân moiré, pixel lưới, phản sáng) và ảnh in (texture giấy) nằm ở **chi tiết nhỏ**.

**Chỉ số (chuẩn ISO/IEC 30107-3):**
- **APCER** = tỉ lệ tấn công bị nhận nhầm là THẬT (lỗi an ninh nguy hiểm nhất)
- **BPCER** = tỉ lệ người thật bị nhận nhầm là GIẢ (gây phiền cho người dùng)
- **ACER** = (APCER + BPCER) / 2
- Thêm AUC và **APCER cho từng loại tấn công** (in / điện thoại / màn hình)

### 3.6 Khi chạy realtime

- **Liveness đứng thứ hai trong pipeline** (sau detection, trước recognition). Mặt bị đánh giá SPOOF sẽ bị dừng ngay: không nhận diện, không ghi điểm danh. Vì vậy APCER (tấn công lọt qua) là chỉ số an ninh quan trọng nhất của cả hệ thống.
- **Làm mượt:** trung bình `score` qua `smooth_window = 10` frame gần nhất của **cùng một khuôn mặt**. Tránh nhãn nhảy REAL/SPOOF liên tục.
- **Hysteresis (tuỳ chọn):** chuyển sang REAL khi score > 0,6, chỉ quay lại SPOOF khi score < 0,4.
- **Bảng test webcam** (đưa vào report):

| Điều kiện | Thật → REAL | In → SPOOF | Điện thoại → SPOOF | Màn hình → SPOOF |
|---|---|---|---|---|
| Sáng | x/20 | x/20 | x/20 | x/20 |
| Tối | | | | |
| Ngược sáng | | | | |

---

## 4. Innovation: liveness thử thách (challenge–response)

**Lý do:** model tĩnh chỉ nhìn từng frame, nên có thể bị qua mặt bởi ảnh chất lượng cao hoặc video replay. Thử thách **ngẫu nhiên** buộc người dùng phản hồi theo thời gian thực, điều mà ảnh tĩnh không làm được và video quay sẵn khó làm đúng. Ngân hàng và ứng dụng eKYC dùng chính cơ chế này.

**Phương pháp:**
1. MediaPipe **Face Mesh** → landmark mắt.
2. **Eye Aspect Ratio:** `EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2‖p1−p4‖)`. Chỉ số landmark: mắt trái `[33, 160, 158, 133, 153, 144]`, mắt phải `[362, 385, 387, 263, 373, 380]`.
3. **Chớp mắt** = EAR < 0,21 trong ≥ 2 frame liên tiếp, sau đó mở lại. Hiệu chỉnh ngưỡng theo dữ liệu nhóm.
4. **Quay đầu** = vị trí mũi lệch sang trái/phải so với tâm khung mặt vượt một tỉ lệ nhất định.
5. **Thử thách ngẫu nhiên:** ví dụ "Blink twice", "Turn your head left", "Turn right, then blink". Thời gian chờ 5 giây.
6. **Quyết định:** chỉ ghi điểm danh khi **model REAL** *và* **vượt qua thử thách**.

**Đánh giá (đưa vào individual report):**

| Kịch bản | Số lần thử | Vượt qua | Tỉ lệ |
|---|---|---|---|
| Người thật làm đúng thử thách | 40 | | (càng cao càng tốt) |
| Ảnh in | 20 | | (phải là 0) |
| Ảnh trên điện thoại | 20 | | (phải là 0) |
| Video replay có chớp mắt | 20 | | (thấp nhờ thử thách ngẫu nhiên) |

Ghi thêm: thời gian trung bình để hoàn thành thử thách, phản ánh trải nghiệm người dùng.

---

## 5. Phụ thuộc với người khác

| Cần gì | Từ ai | Khi nào |
|---|---|---|
| Cả nhóm có mặt ở buổi quay | Cả nhóm | **T7 31/10** |
| `FaceDetector` (để crop khi tách frame **giống hệt** lúc chạy app) | Hùng | T5 29/10 |
| `plot_style.py` | Kiên | T4 4/11 |
| **Giao cho Kiên:** weights + `TorchLivenessChecker` | → Kiên | CN 8/11 |
| **Giao cho Kiên:** module thử thách + trạng thái UI | → Kiên | T3 17/11 |
| **Giao cho Hưng:** thông tin dataset cho mục 3.1 | → Hưng | T6 13/11 |

---

## 6. Chuẩn bị phỏng vấn

1. Các loại tấn công giả mạo khuôn mặt là gì? Hệ thống chặn được loại nào, chưa chặn được loại nào (ví dụ mặt nạ 3D)?
2. Model nhìn vào dấu hiệu gì để phân biệt mặt thật với ảnh trên màn hình?
3. APCER, BPCER, ACER là gì? Với hệ thống điểm danh, chỉ số nào quan trọng hơn? Vì sao?
4. Domain gap là gì? Nhóm phát hiện và giảm nó như thế nào? (Thí nghiệm train công khai → test tự quay.)
5. Vì sao phải chia train/val theo người?
6. Vì sao cần làm mượt theo thời gian? `smooth_window` lớn quá hoặc nhỏ quá thì sao?
7. EAR được tính thế nào? Vì sao thử thách ngẫu nhiên chống được video replay?
8. Vì sao chọn MobileNetV3 thay vì ResNet-50? (Tốc độ realtime trên laptop.)
