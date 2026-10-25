# 02 — Timeline 4 tuần và thứ tự ưu tiên

> **4 tuần làm hệ thống:** 26/10 → 22/11 · **Tuần cuối viết report:** 23/11 → 28/11 (nộp thứ Bảy)
> Chi tiết theo ngày của từng người nằm trong `docs/members/`.
> **TV1** = Trương Nam Hùng · **TV2** = Nguyễn Hữu Hiếu · **TV3** = Bùi Tiến Hưng · **TV4** = Nguyễn Thành Kiên (Team Leader / PM)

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
| **1** | Hỏi giảng viên 3 câu (`00_TONG_QUAN_DU_AN.md` mục 9) | 💣 | 0,5 giờ | **T2 26/10** | Kiên |
| **2** | Setup môi trường cả nhóm | 💣👥 | 2–3 giờ/người | **T2 26/10** | Cả nhóm |
| **3** | Tải dataset (đặc biệt dataset spoof rất nặng) | ⏳ | 2–6 giờ chờ | **T2 26/10** | Hùng, Hiếu, Hưng |
| **4** | Buổi quay dữ liệu spoof | 👥⏳💣 | 3 giờ chuẩn bị + 2 giờ quay | **T7 31/10** | Hiếu điều phối, cả 4 tham gia |
| **5** | **Face detector** (Hiếu cần để tách frame, Kiên cần cho pipeline) | 💣👥 | 4 giờ | **T4 28/10** | Hùng |
| **6** | Pipeline khung + model giả (dummy), chạy được từ đầu đến cuối | 💣 | 12–15 giờ | **T2 26/10** | Kiên |
| **7** | Train Triplet (batch-hard) | 🔁⏳ | 15–20 giờ GPU, 10 giờ người | **CN 1/11** | Hùng |
| **8** | Fine-tune emotion ResNet-18 | ⏳🔁 | 6–10 giờ GPU | **CN 1/11** | Hưng |
| **9** | Innovation của Hùng (nếu chọn A: khẩu trang, có train) | ⏳🔁 | 6–12 giờ | **T3 10/11** | Hùng |
| **10** | Test liveness trên webcam thật và chỉnh ngưỡng | 🔁💣 | 6 giờ | **T2 9/11** | Hiếu |
| **11** | Viết nháp Methodology (ngay khi model xong) | ⏳ | 3–4 giờ/người | **Tuần 3** | Cả nhóm |
| **12** | Tập dượt video | 👥🔁💣 | 3 × 1 giờ | **T5 19/11** | Cả nhóm, Kiên đạo diễn |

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

    section TV1 Hung (Truong) - Detection + Recognition
    Dataloader + Softmax       :t1a, 2026-10-26, 5d
    Face detector              :crit, t1e, 2026-10-28, 2d
    Face database + matching   :t1f, 2026-11-04, 2d
    Triplet batch-hard         :crit, t1b, 2026-11-01, 8d
    ArcFace + 6-result table   :t1c, 2026-11-07, 7d
    Innovation (A or B)        :t1d, 2026-11-10, 8d

    section TV2 Hieu - Liveness
    Dataset + recording plan   :t2a, 2026-10-26, 5d
    Frame extraction + train v1:t2b, 2026-11-01, 7d
    Webcam test + model compare:crit, t2c, 2026-11-08, 7d
    Innovation blink challenge :t2d, 2026-11-12, 7d

    section TV3 Hung (Bui) - Emotion
    FER-2013 + CNN baseline    :t3a, 2026-10-26, 6d
    Fine-tune ResNet-18        :t3b, 2026-11-01, 8d
    Evaluation + system test plan :t3c, 2026-11-08, 6d
    Innovation emotion trends  :t3d, 2026-11-11, 8d

    section TV4 Kien - PM + Integration
    PM setup + pipeline skeleton:crit, t4a, 2026-10-26, 7d
    Registration UI + attendance logic :t4b, 2026-11-02, 7d
    Real models + FPS tuning   :crit, t4c, 2026-11-09, 7d
    Innovation alerts + reports:t4d, 2026-11-12, 7d
```

---

## 3. Lịch theo tuần

### 🟦 TUẦN 1 (T2 26/10 → CN 1/11): Nền móng và việc chờ lâu

**Mục tiêu tuần:** mọi người có môi trường chạy được, dataset đã tải xong, dữ liệu spoof đã quay, app khung chạy với model giả, và **job train đầu tiên đã chạy**.

| | Ưu tiên 1 (T2–T3) | Ưu tiên 2 (T4–T6) | Ưu tiên 3 (T7–CN) |
|---|---|---|---|
| **Hùng** | Setup; tải dataset face; **kiểm tra kích thước ảnh và cách crop** | Gửi job **Softmax** (chạy nền); **face detector → giao Hiếu, Kiên (T5 29)**; script ROC/AUC | Tham gia quay spoof (T7); **bắt đầu Triplet** (CN) |
| **Hiếu** | Setup; **bắt đầu tải dataset spoof ngay** (rất nặng); viết kịch bản quay + form đồng ý | Chuẩn bị đạo cụ: in ảnh A4 của 4 người, sạc điện thoại/tablet; viết script tách frame | **🎬 T7 31/10: buổi quay dữ liệu (2 giờ)**; CN: tách frame, chia train/val theo người |
| **Hưng** | Setup; tải FER-2013; phân tích phân bố lớp | Train **CNN baseline** (mini-Xception) | Bắt đầu fine-tune **ResNet-18**; tham gia quay spoof (T7) |
| **Kiên** | **Hỏi giảng viên**; repo, Drive, GPU booking, **bảng tiến độ GitHub Projects**; hỗ trợ setup cho cả nhóm | Khung PyQt5 + thread video | **Pipeline chạy với model giả** + detector của Hùng; tham gia quay spoof (T7); chủ trì họp CN |

**Họp CN 1/11 (30 phút):** demo app khung; kiểm tra dữ liệu spoof đủ chưa; xem loss curve đầu tiên.

---

### 🟩 TUẦN 2 (T2 2/11 → CN 8/11): Train các model chính

**Mục tiêu tuần:** **mỗi module có ít nhất một model thật**, đã xuất weights lên Drive.

| | Việc chính | Đầu ra cuối tuần |
|---|---|---|
| **Hùng** | Hoàn thiện Triplet batch-hard; **face database + matching** (`enroll`, `identify`); đánh giá AUC 4 dòng; viết `FaceEmbedder` thật | `softmax_best.pth`, `triplet_best.pth`, API `FaceDatabase`, bảng AUC 4 dòng |
| **Hiếu** | Train **MobileNetV3** trên dataset công khai + tự quay; tính APCER/BPCER/ACER; viết `LivenessChecker` thật | `mobilenetv3_v1.pth`, bảng chỉ số v1 |
| **Hưng** | Hoàn thiện ResNet-18 (class weights, augmentation); confusion matrix; viết `EmotionClassifier` thật; tìm bộ icon cảm xúc (Twemoji, CC-BY 4.0); **viết test plan toàn hệ thống** | `resnet18_best.pth`, `mini_xception_best.pth`, icon trong `app/assets/emotions/` |
| **Kiên** | **Giao diện đăng ký** (chụp 8 ảnh có kiểm tra chất lượng, gọi `FaceDatabase` của Hùng); overlay thông tin; logic điểm danh (REAL liên tục N frame + cooldown); **`plot_style.py`** | Pipeline đăng ký và nhận diện được (dùng `DummyEmbedder`) |

### 🚩 MỐC KIỂM TRA 1 — Chủ nhật 8/11

| Module | Điều kiện ĐẠT | Nếu KHÔNG đạt → phương án dự phòng |
|---|---|---|
| Detection & Recognition | Detector đã giao; Softmax có AUC; Triplet đã train được (dù AUC còn thấp); face database chạy được | Triplet chọn ngẫu nhiên; Hưng hỗ trợ chạy job; Hùng chọn innovation B |
| Anti-spoof | Phân biệt được ảnh điện thoại trên webcam ở mức chấp nhận được | Chỉ train trên dữ liệu tự quay; quay thêm buổi 2 |
| Emotion | Accuracy test ≥ 55% với ít nhất 1 model | Dùng mini-Xception làm model chính |
| Pipeline + GUI | Đăng ký + nhận diện + hiển thị chạy với model giả | Giản lược UI (bỏ trang lịch sử) |

**Họp CN 8/11 (45 phút, Kiên chủ trì):** từng người demo; quyết định giữ hay kích hoạt phương án dự phòng; giao weights cho Kiên.

---

### 🟨 TUẦN 3 (T2 9/11 → CN 15/11): Tích hợp thật và bắt đầu innovation

**Mục tiêu tuần:** **hệ thống chạy từ đầu đến cuối với model thật**; mọi người bắt đầu innovation; mỗi người có **bản nháp Methodology**.

| | Việc chính (ưu tiên trên xuống) | Innovation (bắt đầu) |
|---|---|---|
| **Hùng** | ArcFace → bảng **3 loss × 2 metric**; vẽ ROC chung; chọn **ngưỡng** từ ROC → `config.yaml`; test webcam cùng Kiên | A: khẩu trang tổng hợp + fine-tune · hoặc B: cập nhật template |
| **Hiếu** | **Test trực tiếp trên webcam** ở nhiều điều kiện ánh sáng; chỉnh ngưỡng và `smooth_window`; so sánh với CNN nhỏ | Liveness thử thách: tính EAR, phát hiện chớp mắt |
| **Hưng** | Chốt model; macro-F1; thử emotion trên webcam (domain gap 48×48 grayscale); nháp mục 3.1 Datasets; **điều phối kiểm thử Mốc 2** | Ghi log cảm xúc theo thời gian, làm mượt |
| **Kiên** | **Thay model giả bằng model thật**; đo FPS; tối ưu (liveness chặn sớm, emotion mỗi 3 frame); gom hình/bảng vào `results/` | Ghi sự kiện người lạ + ảnh chụp |
| **Cả nhóm** | **Viết nháp Methodology** cho phần của mình (Google Docs trong Drive `report/`) | |

### 🚩 MỐC KIỂM TRA 2 — Chủ nhật 15/11

Hưng điều phối buổi kiểm thử theo test plan (`members/TV3_EMOTION.md` mục 3.5); Kiên chủ trì quyết định.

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
| T4 18 | Kiên hoàn thành kịch bản video và gom đủ biểu đồ/bảng cho report; Hưng chạy lại test plan trên bản `main` |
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
| T4 25 | **Kiên biên tập final report:** ghép, thống nhất giọng văn, kiểm tra ≤ 12 trang | Kiên |
| T5 26 | **Đọc chéo:** Hùng↔Hiếu, Hưng↔Kiên đọc phần của nhau; kiểm tra số liệu khớp `results/` | Cả nhóm |
| T6 27 | Bản cuối; kiểm tra link video ở chế độ công khai (mở bằng cửa sổ ẩn danh); dọn code, cập nhật README | Kiên |
| **T7 28/11** | 📤 **NỘP trước 12:00 trưa** (source code, report, link video, individual report, peer evaluation) | Kiên nộp phần nhóm, mỗi người nộp phần cá nhân |

---

## 4. Ước tính khối lượng mỗi người

| | Tuần 1 | Tuần 2 | Tuần 3 | Tuần 4 | Report | **Tổng** |
|---|---|---|---|---|---|---|
| Hùng (TV1) | 17 giờ | 16 giờ | 15 giờ | 10 giờ | 10 giờ | **≈ 68 giờ** (≈ 74 nếu chọn innovation A) |
| Hiếu (TV2) | 15 giờ | 13 giờ | 14 giờ | 10 giờ | 9 giờ | **≈ 61 giờ** |
| Hưng (TV3) | 12 giờ | 13 giờ | 15 giờ | 12 giờ | 10 giờ | **≈ 62 giờ** |
| Kiên (TV4) | 15 giờ | 13 giờ | 15 giờ | 12 giờ | 12 giờ | **≈ 67 giờ** |

Trung bình khoảng **13–15 giờ/tuần/người**.
- **Hùng** cao nhất vì agreement giao cho Hùng 4 mảng (detection, embedding/matching, face database, đánh giá). Plan bù bằng cách chuyển GPU booking sang Kiên, cho Hùng dùng quota Kaggle của Kiên, và cho Hùng chọn innovation nhẹ (B) nếu trễ.
- **Kiên** cao thứ hai vì kiêm PM, biên tập report và đạo diễn video. Bù lại, innovation của Kiên thuộc loại đơn giản (★★).

> Peer evaluation điều chỉnh điểm nhóm. Bảng trên là cơ sở để khối lượng công việc **công bằng và minh bạch**.

---

## 5. Nhịp họp

| Khi nào | Thời lượng | Nội dung |
|---|---|---|
| **Chủ nhật** hằng tuần, 20:00 | 30–45 phút | Demo, xét mốc kiểm tra, phân việc tuần sau |
| **Thứ Tư** hằng tuần | 15 phút (hoặc nhắn tin) | Mỗi người trả lời: *Đã xong gì? Sắp làm gì? Đang bị chặn ở đâu?* |
| Bất cứ lúc nào | — | Bị chặn **quá 2 giờ** → nhắn nhóm ngay, không im lặng |
