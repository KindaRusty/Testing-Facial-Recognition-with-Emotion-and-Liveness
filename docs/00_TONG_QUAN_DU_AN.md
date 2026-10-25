# 00 — Tổng quan dự án SmartAttend

> **Môn:** COS30082 Applied Machine Learning · **Nhóm:** 4 người · **Hạn nộp:** thứ Bảy **28/11/2026**
> **Phỏng vấn:** buổi tutorial tuần 12 (⚠️ kiểm tra ngày cụ thể; nếu trước 28/11 thì dời toàn bộ timeline lên sớm hơn)

## Danh sách tài liệu

| File | Nội dung | Ai cần đọc |
|---|---|---|
| `00_TONG_QUAN_DU_AN.md` | Phạm vi, kiến trúc, đối chiếu yêu cầu đề bài | Cả nhóm, **đọc đầu tiên** |
| `01_SETUP_MOI_TRUONG.md` | Cài đặt môi trường từng bước | Cả nhóm, **làm xong trước hết thứ Ba 27/10** |
| `02_TIMELINE_4_TUAN.md` | Lịch tổng thể, thứ tự ưu tiên, mốc kiểm tra | Cả nhóm |
| `03_QUY_UOC_VA_INTERFACE.md` | Git, interface giữa các module, quy tắc code | Cả nhóm |
| `04_REPORT_VIDEO_NOP_BAI.md` | Dàn ý report, kịch bản video, checklist nộp bài, chuẩn bị phỏng vấn | Cả nhóm |
| `members/TV1_FACE_RECOGNITION.md` | Việc chi tiết của Thành viên 1 | TV1 |
| `members/TV2_ANTI_SPOOFING.md` | Việc chi tiết của Thành viên 2 | TV2 |
| `members/TV3_EMOTION.md` | Việc chi tiết của Thành viên 3 | TV3 |
| `members/TV4_GUI_INTEGRATION.md` | Việc chi tiết của Thành viên 4 | TV4 |

---

## 1. Dự án trong một câu

**SmartAttend** là hệ thống điểm danh doanh nghiệp chạy realtime qua webcam. Hệ thống nhận diện nhân viên bằng face embedding, chặn gian lận bằng ảnh in hoặc màn hình điện thoại, hiển thị cảm xúc, và mời đăng ký khi gặp người lạ. Mọi model đều do nhóm tự train hoặc fine-tune.

## 2. Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Webcam frame BGR] --> B[Face Detection + Alignment<br/>MediaPipe → RGB face 112×112<br/><b>TV4</b>]
    B --> C{Anti-Spoofing<br/><b>TV2</b>}
    C -- SPOOF --> X[Red alert<br/>no attendance logged]
    C -- REAL --> D[Face Embedding 512-D<br/><b>TV1</b>]
    D --> E{Cosine matching<br/>against database}
    E -- match --> F[Show name + log attendance]
    E -- no match --> G[Prompt new registration]
    B --> H[Emotion, 7 classes<br/><b>TV3</b>]
    H --> I[Emotion icon + label]
    F & G & I & X --> J[PyQt5 GUI + SQLite<br/><b>TV4</b>]
```

## 3. Phạm vi: bắt buộc / mở rộng / dự phòng

| Module | ✅ Bắt buộc (lõi) | ➕ Mở rộng (nếu kịp) | 🛟 Dự phòng (nếu gặp sự cố) |
|---|---|---|---|
| **Face Recognition** (TV1) | ResNet-18 + **Softmax** và **Triplet (batch-hard)**; Cosine vs Euclidean; ROC/AUC | **ArcFace** (thay lớp cuối, khoảng 1–2 ngày) | Triplet chọn ngẫu nhiên; backbone nhỏ hơn |
| **Anti-Spoofing** (TV2) | MobileNetV3 nhị phân, dataset công khai + **dữ liệu tự quay** | So sánh với CNN nhỏ tự thiết kế | Chỉ dùng dữ liệu tự quay |
| **Emotion** (TV3) | Fine-tune ResNet-18 trên **FER-2013** | So sánh với mini-Xception | Chỉ dùng CNN nhỏ |
| **GUI** (TV4) | PyQt5: video realtime, tên, liveness, cảm xúc, đăng ký | Trang lịch sử điểm danh | Tkinter / cửa sổ OpenCV |

**Nguyên tắc:** mỗi module có **ít nhất 2 model để so sánh**, vì report bắt buộc phải *"compare the performance of different models and justify the selection"*.

## 4. Đối chiếu yêu cầu đề bài

| Mục đề bài | Yêu cầu | Ai | Đáp ứng bằng |
|---|---|---|---|
| 2.1 | Face embedding bằng CNN, làm **cả** metric learning và classification | TV1 | Triplet + Softmax (+ ArcFace) |
| 2.2 | ROC + AUC trên `verification_pairs_val.txt` | TV1 | `results/figures/roc_recognition.png`, `results/tables/recognition_auc.csv` |
| 2.3 | Nghiên cứu và so sánh Cosine / Euclidean | TV1 | Bảng 3 loss × 2 metric |
| 3 | Anti-spoofing **tự train**, tích hợp liền mạch | TV2 | MobileNetV3 + dữ liệu tự quay, chạy trong cùng pipeline |
| 4 | Emotion realtime, icon + nhãn, **tự train trên dataset công khai** | TV3 | ResNet-18 trên FER-2013, icon trên GUI |
| 5 | Dùng dataset Kaggle; được thêm dữ liệu khác | TV1 | Dataset Kaggle của môn học |
| 6 | Webcam realtime, tự nhận diện, mời đăng ký người lạ, hiện đồng thời tên + liveness + cảm xúc | TV4 | PyQt5 GUI |
| 7 | Mỗi người một innovation, demo trong video, giải thích trong individual report | Cả 4 | Xem bảng mục 6 |
| 8 | Group report ≤ 12 trang: Methodology, Results, Discussion | Cả 4 | `04_REPORT_VIDEO_NOP_BAI.md` |
| 9 | Video 5–10 phút, **một lần quay liên tục**, thời lượng nói đều, lộ mặt khi nói | Cả 4 | Quay thứ Bảy 21/11 |
| 10 | Individual report ≤ 5 trang | Mỗi người | `04_REPORT_VIDEO_NOP_BAI.md` |
| — | **Không dùng model pre-trained nguyên vẹn mà không train thêm** | Cả 4 | ImageNet backbone **chỉ** làm điểm khởi đầu, luôn fine-tune |

## 5. Phân vai

| | Vai trò nhóm | Vai trò phụ |
|---|---|---|
| **TV1** | Face Recognition | Quản lý quota GPU chung (lịch Colab/Kaggle) |
| **TV2** | Anti-Spoofing | Điều phối buổi tự quay dữ liệu, phụ trách đạo đức và đồng ý (consent) |
| **TV3** | Emotion | Phụ trách đánh giá chung: style biểu đồ, bảng kết quả cho report |
| **TV4** | GUI, database, tích hợp | **Trưởng nhóm kỹ thuật**: quản lý repo, ghép report, đạo diễn video |

## 6. Innovation cá nhân

| | Tính năng | Vì sao "significantly enhance" hệ thống | Có train model? | Độ khó |
|---|---|---|---|---|
| TV1 | **Nhận diện khi đeo khẩu trang** | Nhân viên đeo khẩu trang vẫn điểm danh được (bối cảnh sau COVID, môi trường y tế, nhà máy) | ✅ Fine-tune với ảnh khẩu trang tổng hợp | ★★★★ |
| TV2 | **Liveness thử thách** (chớp mắt / quay đầu ngẫu nhiên) | Lớp bảo vệ thứ hai, chống được cả video replay mà model tĩnh có thể bỏ sót | Phương pháp (Eye Aspect Ratio từ landmark) | ★★★ |
| TV3 | **Phân tích xu hướng cảm xúc** + cảnh báo tinh thần | Biến dữ liệu cảm xúc thành insight cho HR, đúng ý *"workplace sentiment analysis"* trong đề | Phương pháp (làm mượt theo thời gian, thống kê) | ★★ |
| TV4 | **Cảnh báo người lạ** + báo cáo điểm danh CSV/Excel | Tăng an ninh và giúp quản lý dùng được ngay | Phương pháp (logic theo dõi + lưu sự kiện) | ★★ |

## 7. Công nghệ

| Hạng mục | Công cụ | Ghi chú |
|---|---|---|
| Ngôn ngữ | Python **3.11** | Cả nhóm dùng cùng phiên bản |
| Deep learning | PyTorch 2.4 + timm | timm cung cấp backbone ImageNet để fine-tune |
| Phát hiện mặt | MediaPipe Face Detection | ⚠️ Hỏi tutor có được dùng không |
| Thị giác máy tính | OpenCV | Webcam, xử lý ảnh |
| GUI | PyQt5 | Chạy model trên thread riêng để không đơ giao diện |
| Database | SQLite | Có sẵn trong Python, không cần server |
| Train | Google Colab / Kaggle Notebook | 4 tài khoản Kaggle × khoảng 30 giờ GPU/tuần |
| Lưu trữ chung | GitHub (code) + Google Drive (data, weights) | Không commit data hay weights lên git |

## 8. Ba câu hỏi phải hỏi tutor trong tuần 1

1. Có được dùng **MediaPipe / MTCNN** để phát hiện và căn chỉnh mặt không? (Nếu không, TV4 phải train detector, cần đổi plan.)
2. Điểm của mục **Project Report** và **Individual Report** là bao nhiêu? (Bảng điểm trong đề không ghi.)
3. Buổi **phỏng vấn tuần 12** là ngày nào, và có yêu cầu chạy demo trực tiếp không?

> Ghi câu trả lời vào đây sau khi hỏi:
> 1. …
> 2. …
> 3. …
