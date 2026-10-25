# 02 — Timeline 4 tuần và thứ tự ưu tiên

> **4 tuần làm hệ thống:** 26/10 → 22/11 · **Tuần cuối viết report:** 23/11 → 28/11 (nộp thứ Bảy)
> Chi tiết theo ngày của từng người nằm trong `docs/members/`.

---

## 1. Nguyên tắc sắp xếp: việc tốn thời gian làm trước

Một việc được xếp lên đầu nếu có **ít nhất một** trong 4 đặc điểm sau:

| Đặc điểm | Vì sao phải làm sớm | Ví dụ |
|---|---|---|
| ⏳ **Thời gian chờ dài** (máy chạy, người chờ) | Bắt đầu sớm thì trong lúc chờ vẫn làm được việc khác | Tải dataset lớn, train model trên GPU |
| 👥 **Phụ thuộc nhiều người** | Khó xếp lịch chung, dễ bị hoãn | Buổi quay dữ liệu spoof (cần cả 4 người) |
| 🔁 **Cần thử nhiều lần** | Lần đầu hầu như không bao giờ thành công | Triplet loss, chọn ngưỡng liveness |
| 💣 **Rủi ro cao nếu phát hiện muộn** | Phát hiện ở tuần 4 thì không còn thời gian sửa | Tích hợp 3 model vào app realtime, domain gap của anti-spoofing |

### Bảng xếp hạng ưu tiên

| Hạng | Việc | Đặc điểm | Ước tính | Bắt đầu | Người |
|---|---|---|---|---|---|
| **1** | Hỏi tutor 3 câu (`00_TONG_QUAN_DU_AN.md` mục 8) | 💣 | 0,5 giờ | **T2 26/10** | TV4 |
| **2** | Setup môi trường cả nhóm | 💣👥 | 2–3 giờ/người | **T2 26/10** | Cả nhóm |
| **3** | Tải dataset (đặc biệt dataset spoof rất nặng) | ⏳ | 2–6 giờ chờ | **T2 26/10** | TV1, TV2, TV3 |
| **4** | Buổi quay dữ liệu spoof | 👥⏳💣 | 3 giờ chuẩn bị + 2 giờ quay | **T7 31/10** | TV2 điều phối, cả 4 tham gia |
| **5** | App khung + model giả (dummy), chạy được từ đầu đến cuối | 💣 | 12–15 giờ | **T2 26/10** | TV4 |
| **6** | Train Triplet (batch-hard) | 🔁⏳ | 15–20 giờ GPU, 10 giờ người | **T6 30/10** | TV1 |
| **7** | Fine-tune emotion ResNet-18 | ⏳🔁 | 6–10 giờ GPU | **CN 1/11** | TV3 |
| **8** | Chuẩn bị dữ liệu khẩu trang (innovation TV1, có train) | ⏳🔁 | 8 giờ | **T2 9/11** | TV1 |
| **9** | Test anti-spoofing trên webcam thật và chỉnh ngưỡng | 🔁💣 | 6 giờ | **T2 9/11** | TV2 |
| **10** | Viết nháp Methodology (ngay khi model xong) | ⏳ | 3–4 giờ/người | **Tuần 3** | Cả nhóm |
| **11** | Tập dượt video | 👥🔁💣 | 3 × 1 giờ | **T5 19/11** | Cả nhóm |

---

## 2. Gantt tổng thể

```mermaid
gantt
    title SmartAttend: 26/10 → 28/11/2026
    dateFormat  YYYY-MM-DD
    axisFormat  %d/%m

    section Whole team
    Environment setup          :crit, s1, 2026-10-26, 2d
    Record spoof data          :crit, m1, 2026-10-31, 1d
    Milestone 1 - model per module :milestone, g1, 2026-11-08, 0d
    Milestone 2 - end-to-end   :milestone, g2, 2026-11-15, 0d
    Code freeze                :milestone, cf, 2026-11-18, 0d
    Video rehearsal            :v0, 2026-11-19, 2d
    Final video recording      :crit, v1, 2026-11-21, 1d
    Write + merge report       :r1, 2026-11-23, 5d
    Submission                 :milestone, sub, 2026-11-28, 0d

    section TV1 Recognition
    Dataloader + Softmax       :t1a, 2026-10-26, 5d
    Triplet batch-hard         :crit, t1b, 2026-10-30, 9d
    ArcFace + 6-result table   :t1c, 2026-11-07, 7d
    Innovation masked faces    :t1d, 2026-11-09, 10d

    section TV2 Anti-spoofing
    Dataset + recording plan   :t2a, 2026-10-26, 5d
    Frame extraction + train v1:t2b, 2026-11-01, 7d
    Webcam test + model compare:crit, t2c, 2026-11-08, 7d
    Innovation blink challenge :t2d, 2026-11-12, 7d

    section TV3 Emotion
    FER-2013 + CNN baseline    :t3a, 2026-10-26, 6d
    Fine-tune ResNet-18        :t3b, 2026-11-01, 8d
    Evaluation + plot style    :t3c, 2026-11-08, 6d
    Innovation emotion trends  :t3d, 2026-11-11, 8d

    section TV4 GUI
    Detector + GUI khung + dummy:crit, t4a, 2026-10-26, 7d
    Registration + matching + SQLite :t4b, 2026-11-02, 7d
    Real models + FPS tuning   :crit, t4c, 2026-11-09, 7d
    Innovation alerts + reports:t4d, 2026-11-12, 7d
```

---

## 3. Lịch theo tuần

### 🟦 TUẦN 1 (T2 26/10 → CN 1/11): Nền móng và việc chờ lâu

**Mục tiêu tuần:** mọi người có môi trường chạy được, dataset đã tải xong, dữ liệu spoof đã quay, app khung chạy với model giả, và **job train đầu tiên đã chạy**.

| | Ưu tiên 1 (T2–T3) | Ưu tiên 2 (T4–T6) | Ưu tiên 3 (T7–CN) |
|---|---|---|---|
| **TV1** | Setup; tải dataset face; **kiểm tra kích thước ảnh và cách crop** | Dataloader; train **Softmax baseline** (job đầu tiên); script ROC/AUC | **Bắt đầu Triplet** (P×K sampler); tham gia quay spoof (T7) |
| **TV2** | Setup; **bắt đầu tải dataset spoof ngay** (rất nặng); viết kịch bản quay + form đồng ý | Chuẩn bị đạo cụ: in ảnh A4 của 4 người, sạc điện thoại/tablet; viết script tách frame | **🎬 T7 31/10: buổi quay dữ liệu (2 giờ)**; CN: tách frame, chia train/val theo người |
| **TV3** | Setup; tải FER-2013; phân tích phân bố lớp | Train **CNN baseline** (mini-Xception) | Bắt đầu fine-tune **ResNet-18**; tạo `plot_style.py` dùng chung; tham gia quay spoof (T7) |
| **TV4** | **Hỏi tutor**; tạo repo, Drive, GPU booking; hỗ trợ setup cho cả nhóm | Module **detector MediaPipe** (theo `FaceDetector`); khung PyQt5 + thread video | **App chạy với model giả** (khung mặt + tên + liveness + emotion giả); schema SQLite; tham gia quay spoof (T7) |

**Họp CN 1/11 (30 phút):** demo app khung; kiểm tra dữ liệu spoof đủ chưa; xem loss curve đầu tiên.

---

### 🟩 TUẦN 2 (T2 2/11 → CN 8/11): Train các model chính

**Mục tiêu tuần:** **mỗi module có ít nhất một model thật**, đã xuất weights lên Drive.

| | Việc chính | Đầu ra cuối tuần |
|---|---|---|
| **TV1** | Hoàn thiện Triplet batch-hard (chỉnh margin, learning rate); đánh giá AUC cho Softmax + Triplet × Cosine + Euclidean; viết `FaceEmbedder` thật | `softmax_best.pth`, `triplet_best.pth`, bảng AUC 4 dòng |
| **TV2** | Train **MobileNetV3** trên dataset công khai + tự quay; tính APCER/BPCER/ACER; viết `LivenessChecker` thật | `mobilenetv3_v1.pth`, bảng chỉ số v1 |
| **TV3** | Hoàn thiện ResNet-18 (class weights, augmentation); confusion matrix; viết `EmotionClassifier` thật; tìm bộ icon cảm xúc (Twemoji, CC-BY 4.0) | `resnet18_best.pth`, `mini_xception_best.pth`, icon trong `app/assets/emotions/` |
| **TV4** | **Luồng đăng ký** (chụp 8 ảnh, lấy trung bình embedding); **so khớp** với database; overlay thông tin; logic điểm danh (REAL liên tục N frame + cooldown) | App đăng ký và nhận diện được (dùng `DummyEmbedder`) |

### 🚩 MỐC KIỂM TRA 1 — Chủ nhật 8/11

| Module | Điều kiện ĐẠT | Nếu KHÔNG đạt → phương án dự phòng |
|---|---|---|
| Recognition | Softmax có AUC; Triplet đã train được (dù AUC còn thấp) | Triplet chọn ngẫu nhiên; TV3 hỗ trợ chạy job |
| Anti-spoof | Phân biệt được ảnh điện thoại trên webcam ở mức chấp nhận được | Chỉ train trên dữ liệu tự quay; quay thêm buổi 2 |
| Emotion | Accuracy test ≥ 55% với ít nhất 1 model | Dùng mini-Xception làm model chính |
| GUI | Đăng ký + nhận diện + hiển thị chạy với model giả | TV1 hỗ trợ; giản lược UI (bỏ trang lịch sử) |

**Họp CN 8/11 (45 phút):** từng người demo; quyết định giữ hay kích hoạt phương án dự phòng; giao weights cho TV4.

---

### 🟨 TUẦN 3 (T2 9/11 → CN 15/11): Tích hợp thật và bắt đầu innovation

**Mục tiêu tuần:** **hệ thống chạy từ đầu đến cuối với model thật**; mọi người bắt đầu innovation; mỗi người có **bản nháp Methodology**.

| | Việc chính (ưu tiên trên xuống) | Innovation (bắt đầu) |
|---|---|---|
| **TV1** | ArcFace → bảng **3 loss × 2 metric**; vẽ ROC chung; chọn **ngưỡng** từ ROC → cập nhật `config.yaml` | Tạo ảnh khẩu trang tổng hợp; fine-tune |
| **TV2** | **Test trực tiếp trên webcam** ở nhiều điều kiện ánh sáng; chỉnh ngưỡng và `smooth_window`; so sánh với CNN nhỏ | Liveness thử thách: tính EAR, phát hiện chớp mắt |
| **TV3** | Chốt model; macro-F1; thử emotion trên webcam (domain gap 48×48 grayscale); gom tất cả biểu đồ vào `results/` | Ghi log cảm xúc theo thời gian, làm mượt |
| **TV4** | **Thay model giả bằng model thật**; đo FPS; tối ưu (emotion mỗi 3 frame, liveness làm mượt); xử lý nhiều mặt cùng lúc | Ghi sự kiện người lạ + ảnh chụp |
| **Cả nhóm** | **Viết nháp Methodology** cho phần của mình (Google Docs trong Drive `report/`) | |

### 🚩 MỐC KIỂM TRA 2 — Chủ nhật 15/11

- [ ] App chạy **liên tục 10 phút** không crash, với cả 3 model thật
- [ ] FPS ≥ 10 trên máy sẽ dùng quay video
- [ ] Đăng ký người mới → nhận diện lại đúng
- [ ] Ảnh điện thoại / ảnh in bị chặn (**SPOOF**)
- [ ] Mỗi người có bản nháp Methodology

---

### 🟥 TUẦN 4 (T2 16/11 → CN 22/11): Hoàn thiện, chốt code, quay video

| Ngày | Việc |
|---|---|
| T2 16 – T3 17 | Hoàn thành innovation và **tích hợp vào app chính** (PR vào `dev`) |
| **T4 18/11** | 🔒 **CHỐT CODE.** Merge `dev` → `main`. Sau ngày này **chỉ sửa lỗi**, không thêm tính năng |
| T4 18 | TV4 hoàn thành kịch bản video; TV3 hoàn thành tất cả biểu đồ và bảng cho report |
| T5 19 – T6 20 | **Tập dượt video 2–3 lần** (quay thử bằng OBS, xem lại, chỉnh lời thoại) |
| T6 20 | **Buổi giảng chéo 2 giờ**: mỗi người giảng phần mình khoảng 25 phút (chuẩn bị phỏng vấn) |
| **T7 21/11** | 🎬 **QUAY VIDEO CHÍNH THỨC** |
| CN 22/11 | Ngày dự phòng quay lại; mọi người hoàn thành nháp Results cho phần mình |

---

### ⬛ TUẦN REPORT (T2 23/11 → T7 28/11)

| Ngày | Việc | Người |
|---|---|---|
| T2 23 – T3 24 | Hoàn thiện group report: phần của mình (Methodology + Results + Discussion) | Mỗi người |
| T2 23 – T4 25 | Viết individual report (≤ 5 trang) | Mỗi người |
| T4 25 | TV4 ghép report; kiểm tra ≤ 12 trang; định dạng thống nhất | TV4 |
| T5 26 | **Đọc chéo:** TV1↔TV2, TV3↔TV4 đọc phần của nhau; kiểm tra số liệu khớp `results/` | Cả nhóm |
| T6 27 | Bản cuối; kiểm tra link video ở chế độ công khai (mở bằng cửa sổ ẩn danh); dọn code, cập nhật README | TV4 |
| **T7 28/11** | 📤 **NỘP trước 12:00 trưa** (source code, report, link video, individual report, peer evaluation) | TV4 nộp phần nhóm, mỗi người nộp phần cá nhân |

---

## 4. Ước tính khối lượng mỗi người

| | Tuần 1 | Tuần 2 | Tuần 3 | Tuần 4 | Report | **Tổng** |
|---|---|---|---|---|---|---|
| TV1 | 14 giờ | 14 giờ | 15 giờ | 10 giờ | 10 giờ | **≈ 63 giờ** |
| TV2 | 15 giờ | 13 giờ | 14 giờ | 10 giờ | 10 giờ | **≈ 62 giờ** |
| TV3 | 12 giờ | 13 giờ | 14 giờ | 12 giờ | 10 giờ | **≈ 61 giờ** |
| TV4 | 16 giờ | 14 giờ | 15 giờ | 12 giờ | 12 giờ | **≈ 69 giờ** |

Trung bình khoảng **13–15 giờ/tuần/người**. TV4 nhiều hơn một chút vì phải ghép report và đạo diễn video. Bù lại, innovation của TV4 thuộc loại đơn giản (★★).

> Peer evaluation điều chỉnh điểm nhóm. Bảng trên là cơ sở để khối lượng công việc **công bằng và minh bạch**.

---

## 5. Nhịp họp

| Khi nào | Thời lượng | Nội dung |
|---|---|---|
| **Chủ nhật** hằng tuần, 20:00 | 30–45 phút | Demo, xét mốc kiểm tra, phân việc tuần sau |
| **Thứ Tư** hằng tuần | 15 phút (hoặc nhắn tin) | Mỗi người trả lời: *Đã xong gì? Sắp làm gì? Đang bị chặn ở đâu?* |
| Bất cứ lúc nào | — | Bị chặn **quá 2 giờ** → nhắn nhóm ngay, không im lặng |
