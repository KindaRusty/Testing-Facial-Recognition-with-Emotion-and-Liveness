# 00 — Tổng quan dự án SmartAttend

> **Môn:** COS30082 Applied Machine Learning · **Nhóm:** 4 người · **Hạn nộp:** thứ Bảy **28/11/2026**
> **Phỏng vấn:** buổi tutorial tuần 12 (⚠️ kiểm tra ngày cụ thể; nếu trước 28/11 thì dời toàn bộ timeline lên sớm hơn)

## Thành viên (theo Team Agreement)

| Mã | Thành viên | Vai trò trong agreement | File việc chi tiết |
|---|---|---|---|
| **TV1** | **Trương Nam Hùng** | Face Detection & Recognition | `members/TV1_FACE_DETECTION_RECOGNITION.md` |
| **TV2** | **Nguyễn Hữu Hiếu** | Liveness Detection | `members/TV2_ANTI_SPOOFING.md` |
| **TV3** | **Bùi Tiến Hưng** | Emotion Recognition | `members/TV3_EMOTION.md` |
| **TV4** | **Nguyễn Thành Kiên** | Team Leader / Project Manager (tích hợp, biên tập report, nộp bài, liên hệ giảng viên) | `members/TV4_LEADER_INTEGRATION.md` |

> ⚠️ **Hùng** (TV1) và **Hưng** (TV3) có tên rất giống nhau. Trong chat, commit và report, luôn ghi **họ tên đầy đủ** hoặc kèm mã TV để tránh nhầm việc.

**Việc chung (theo agreement):** mỗi người viết phần report cho module của mình, tham gia kiểm thử và cùng chuẩn bị demo.

## Danh sách tài liệu

| File | Nội dung | Ai cần đọc |
|---|---|---|
| `00_TONG_QUAN_DU_AN.md` | Thành viên, phạm vi, kiến trúc, đối chiếu đề bài và agreement | Cả nhóm, **đọc đầu tiên** |
| `01_SETUP_MOI_TRUONG.md` | Cài đặt môi trường từng bước | Cả nhóm, **làm xong trước hết thứ Ba 27/10** |
| `02_TIMELINE_4_TUAN.md` | Lịch tổng thể, thứ tự ưu tiên, mốc kiểm tra | Cả nhóm |
| `03_QUY_UOC_VA_INTERFACE.md` | Git, interface giữa các module, quy tắc code | Cả nhóm |
| `04_REPORT_VIDEO_NOP_BAI.md` | Dàn ý report, kịch bản video, checklist nộp bài, chuẩn bị phỏng vấn | Cả nhóm |
| `SYSTEM_TEST_PLAN.md` | Kịch bản kiểm thử toàn hệ thống (10 ca kiểm thử cho Mốc 2 và chốt code) | Cả nhóm |
| `members/TV1_FACE_DETECTION_RECOGNITION.md` | Việc chi tiết của Hùng | Hùng |
| `members/TV2_ANTI_SPOOFING.md` | Việc chi tiết của Hiếu | Hiếu |
| `members/TV3_EMOTION.md` | Việc chi tiết của Hưng | Hưng |
| `members/TV4_LEADER_INTEGRATION.md` | Việc chi tiết của Kiên | Kiên |

---

## 1. Dự án trong một câu

**SmartAttend** là hệ thống điểm danh doanh nghiệp chạy realtime qua webcam. Hệ thống nhận diện nhân viên bằng face embedding, chặn gian lận bằng ảnh in hoặc màn hình điện thoại, hiển thị cảm xúc, và mời đăng ký khi gặp người lạ. Mọi model đều do nhóm tự train hoặc fine-tune.

## 2. Kiến trúc hệ thống

Pipeline chạy theo **đúng thứ tự trong agreement**: camera → detection → liveness → recognition → emotion.

```mermaid
flowchart LR
    A[Camera<br/>BGR frame] --> B[Detection + Alignment<br/>RGB face 112×112<br/><b>Hùng</b>]
    B --> C{Liveness<br/><b>Hiếu</b>}
    C -- SPOOF --> X[Red alert<br/>stop: no recognition,<br/>no attendance]
    C -- REAL --> D[Recognition<br/>embedding + face DB<br/><b>Hùng</b>]
    D --> E[Emotion<br/>7 classes<br/><b>Hưng</b>]
    E --> F[GUI + attendance log<br/><b>Kiên</b>]
    X --> F
```

| Bước | Vì sao đặt ở vị trí này |
|---|---|
| Liveness **trước** recognition | Mặt giả bị chặn ngay, không bao giờ được nhận diện hay ghi điểm danh; tiết kiệm tính toán khi bị tấn công |
| Emotion **sau** recognition | Cảm xúc gắn với đúng nhân viên, nên ghi được log cảm xúc theo người (innovation của Hưng) |
| Kiên ghép tất cả | Mỗi module chỉ cần tuân thủ interface (`03_QUY_UOC_VA_INTERFACE.md`), Kiên nối thành một pipeline |

## 3. Phạm vi: bắt buộc / mở rộng / dự phòng

| Module | ✅ Bắt buộc (lõi) | ➕ Mở rộng (nếu kịp) | 🛟 Dự phòng (nếu gặp sự cố) |
|---|---|---|---|
| **Detection & Recognition** (Hùng) | Detector MediaPipe + căn chỉnh; ResNet-18 + **Softmax** và **Triplet (batch-hard)**; Cosine vs Euclidean; ROC/AUC; face database | **ArcFace** (thay lớp cuối, khoảng 1–2 ngày) | Triplet chọn ngẫu nhiên; backbone nhỏ hơn |
| **Liveness** (Hiếu) | MobileNetV3 nhị phân, dataset công khai + **dữ liệu tự quay**; test ảnh in và màn hình | So sánh với CNN nhỏ tự thiết kế | Chỉ dùng dữ liệu tự quay |
| **Emotion** (Hưng) | Fine-tune ResNet-18 trên **FER-2013**; accuracy + confusion matrix | So sánh với mini-Xception | Chỉ dùng CNN nhỏ |
| **Pipeline + GUI** (Kiên) | PyQt5: video realtime, tên, liveness, cảm xúc, đăng ký, log điểm danh | Trang lịch sử điểm danh | Tkinter / cửa sổ OpenCV |

**Nguyên tắc:** mỗi module có **ít nhất 2 model để so sánh**, vì report bắt buộc phải *"compare the performance of different models and justify the selection"*.

## 4. Đối chiếu yêu cầu đề bài

| Mục đề bài | Yêu cầu | Ai | Đáp ứng bằng |
|---|---|---|---|
| 2.1 | Face embedding bằng CNN, làm **cả** metric learning và classification | Hùng | Triplet + Softmax (+ ArcFace) |
| 2.2 | ROC + AUC trên `verification_pairs_val.txt` | Hùng | `results/figures/roc_recognition.png`, `results/tables/recognition_auc.csv` |
| 2.3 | Nghiên cứu và so sánh Cosine / Euclidean | Hùng | Bảng 3 loss × 2 metric |
| 3 | Anti-spoofing **tự train**, tích hợp liền mạch | Hiếu | MobileNetV3 + dữ liệu tự quay, chạy trong cùng pipeline |
| 4 | Emotion realtime, icon + nhãn, **tự train trên dataset công khai** | Hưng | ResNet-18 trên FER-2013, icon trên GUI |
| 5 | Dùng dataset Kaggle; được thêm dữ liệu khác | Hùng | Dataset Kaggle của môn học |
| 6 | Webcam realtime, tự nhận diện, mời đăng ký người lạ, hiện đồng thời tên + liveness + cảm xúc | Kiên (GUI) + Hùng (face DB) | PyQt5 GUI |
| 7 | Mỗi người một innovation, demo trong video, giải thích trong individual report | Cả 4 | Xem bảng mục 7 |
| 8 | Group report ≤ 12 trang: Methodology, Results, Discussion | Cả 4, **Kiên biên tập** | `04_REPORT_VIDEO_NOP_BAI.md` |
| 9 | Video 5–10 phút, **một lần quay liên tục**, thời lượng nói đều, lộ mặt khi nói | Cả 4, Kiên đạo diễn | Quay thứ Bảy 21/11 |
| 10 | Individual report ≤ 5 trang | Mỗi người | `04_REPORT_VIDEO_NOP_BAI.md` |
| 11 | Nộp source code, report, link video (một người nộp) | **Kiên** | Checklist trong `04_REPORT_VIDEO_NOP_BAI.md` |
| — | **Không dùng model pre-trained nguyên vẹn mà không train thêm** | Cả 4 | ImageNet backbone **chỉ** làm điểm khởi đầu, luôn fine-tune |

## 5. Đối chiếu với Team Agreement

| Agreement ghi | Plan thực hiện bằng |
|---|---|
| **Kiên:** plans tasks and tracks progress | Bảng tiến độ GitHub Projects, họp CN + check-in thứ Tư, chủ trì 2 mốc kiểm tra, quản lý GPU booking |
| **Kiên:** integrates all modules into one pipeline (camera → detection → liveness → recognition → emotion) | `src/smartattend/app/pipeline.py` theo đúng thứ tự này (mục 2); GUI PyQt5 |
| **Kiên:** edits the final report | Ghép và biên tập report, `plot_style.py`, gom hình/bảng trong `results/` |
| **Kiên:** submits deliverables; main contact with the lecturer | Nộp bài T7 28/11; hỏi giảng viên 3 câu ở mục 9 ngay T2 26/10 |
| **Hùng:** face detection | `src/smartattend/detection/` (MediaPipe + căn chỉnh) |
| **Hùng:** face embedding and matching | Softmax / Triplet / ArcFace; `FaceDatabase.identify()` |
| **Hùng:** building the face database | `recognition/face_db.py`: bảng `employees` + `embeddings`, `enroll()` |
| **Hùng:** evaluating recognition accuracy | ROC/AUC/EER trên file cặp + test webcam |
| **Hưng:** prepares the emotion dataset, trains and fine-tunes the CNN | FER-2013, mini-Xception + ResNet-18 |
| **Hưng:** evaluates with accuracy and a confusion matrix | Accuracy, confusion matrix (+ macro-F1 vì dữ liệu lệch lớp) |
| **Hiếu:** builds the liveness check | MobileNetV3 + SmallCNN, làm mượt theo thời gian |
| **Hiếu:** tests against printed-photo and screen-replay attacks | Buổi tự quay (ảnh in, điện thoại, màn hình) + bảng test webcam theo điều kiện |
| **Chung:** everyone writes the report of their module, joins testing, helps prepare the demo | Mỗi người viết Methodology + Results của module mình; buổi quay dữ liệu và kiểm thử Mốc 2 có cả nhóm; mỗi người khoảng 2 phút trong video |

**Phần plan bổ sung so với agreement** (agreement không cấm, nhưng nên báo cả nhóm):
- **Innovation cá nhân** cho mỗi người (đề bài mục 7, chiếm 10 điểm cá nhân)
- **Hiếu** điều phối buổi tự quay dữ liệu spoof (cả nhóm tham gia)
- **Hưng** điều phối kiểm thử toàn hệ thống ở Mốc 2 và viết mục *Datasets* + *Limitations & Ethics* của report (để cân bằng khối lượng)

## 6. Phân vai phụ

| | Vai trò chính | Vai trò phụ |
|---|---|---|
| **Hùng** | Face Detection & Recognition | — (khối lượng chính đã lớn nhất nhóm) |
| **Hiếu** | Liveness Detection | Điều phối buổi tự quay dữ liệu; phụ trách đạo đức và form đồng ý |
| **Hưng** | Emotion Recognition | Điều phối kiểm thử toàn hệ thống; viết mục Datasets + Limitations & Ethics |
| **Kiên** | Team Leader / PM + tích hợp | Repo, Drive, GPU booking, `plot_style.py`, biên tập report, đạo diễn video, nộp bài |

## 7. Innovation cá nhân

| | Tính năng | Vì sao "significantly enhance" hệ thống | Có train model? | Độ khó |
|---|---|---|---|---|
| Hùng | **A.** Nhận diện khi đeo khẩu trang · hoặc **B.** Tự cập nhật template (chọn ở Mốc 1 tuỳ tiến độ) | A: vẫn điểm danh được khi đeo khẩu trang; B: hệ thống tự thích nghi khi ngoại hình nhân viên thay đổi | A: ✅ · B: phương pháp | A: ★★★★ · B: ★★ |
| Hiếu | **Liveness thử thách** (chớp mắt / quay đầu ngẫu nhiên) | Lớp bảo vệ thứ hai, chống được cả video replay mà model tĩnh có thể bỏ sót | Phương pháp (Eye Aspect Ratio từ landmark) | ★★★ |
| Hưng | **Phân tích xu hướng cảm xúc** + cảnh báo tinh thần | Biến dữ liệu cảm xúc thành insight cho HR, đúng ý *"workplace sentiment analysis"* trong đề | Phương pháp (làm mượt theo thời gian, thống kê) | ★★ |
| Kiên | **Cảnh báo người lạ** + báo cáo điểm danh CSV/Excel | Tăng an ninh và giúp quản lý dùng được ngay | Phương pháp (gom cụm embedding + lưu sự kiện) | ★★ |

## 8. Công nghệ

| Hạng mục | Công cụ | Ghi chú |
|---|---|---|
| Ngôn ngữ | Python **3.11** | Cả nhóm dùng cùng phiên bản |
| Deep learning | PyTorch 2.4 + timm | timm cung cấp backbone ImageNet để fine-tune |
| Phát hiện mặt | MediaPipe Face Detection | ⚠️ Hỏi giảng viên có được dùng không |
| Thị giác máy tính | OpenCV | Webcam, xử lý ảnh |
| GUI | PyQt5 | Chạy model trên thread riêng để không đơ giao diện |
| Database | SQLite | Có sẵn trong Python, không cần server |
| Train | Google Colab / Kaggle Notebook | 4 tài khoản Kaggle × khoảng 30 giờ GPU/tuần |
| Lưu trữ chung | GitHub (code) + Google Drive (data, weights) | Không commit data hay weights lên git |
| Theo dõi tiến độ | GitHub Projects | Kiên quản lý, mỗi người tự cập nhật thẻ của mình |

## 9. Ba câu hỏi Kiên hỏi giảng viên trong tuần 1

1. Có được dùng **MediaPipe / MTCNN** để phát hiện và căn chỉnh mặt không? (Nếu không, Hùng phải train detector, cần đổi plan.)
2. Điểm của mục **Project Report** và **Individual Report** là bao nhiêu? (Bảng điểm trong đề không ghi.)
3. Buổi **phỏng vấn tuần 12** là ngày nào, và có yêu cầu chạy demo trực tiếp không?

> Ghi câu trả lời vào đây sau khi hỏi:
> 1. …
> 2. …
> 3. …
