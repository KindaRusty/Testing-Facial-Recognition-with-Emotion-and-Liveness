# 04 — Report, video demo, nộp bài và chuẩn bị phỏng vấn

---

## 1. Group report (≤ 12 trang)

### 1.1 Dàn ý và phân bổ trang

| Mục | Nội dung | Trang | Người viết |
|---|---|---|---|
| **1. Introduction** | Bối cảnh (điểm danh doanh nghiệp), vấn đề (verification là bài toán open-set, rủi ro giả mạo), mục tiêu, đóng góp | 0,5 | Kiên |
| **2. System Framework** | Sơ đồ pipeline camera → detection → liveness → recognition → emotion, lý do của thứ tự này, interface giữa các module, luồng đăng ký | 1,25 | Kiên |
| **3. Methodology** | | | |
| 3.1 Datasets & Preprocessing | Dataset Kaggle, FER-2013, dataset spoof + giao thức tự quay; augmentation | 1 | Hưng (tổng hợp từ Hùng, Hiếu) |
| 3.2 Face Detection & Verification | Detection + căn chỉnh; backbone; **Softmax**, **Triplet** (batch-hard mining), **ArcFace**: công thức loss, siêu tham số, training scheme; Cosine vs Euclidean; face database; cách chọn ngưỡng | 2 | Hùng |
| 3.3 Liveness Detection | Mô hình, loss, siêu tham số; làm mượt theo thời gian; chỉ số ISO (APCER/BPCER/ACER) | 1,25 | Hiếu |
| 3.4 Emotion Recognition | Mô hình, xử lý mất cân bằng lớp, siêu tham số | 1,25 | Hưng |
| 3.5 UI & Integration | Kiến trúc thread, logic điểm danh (N frame REAL + cooldown), log điểm danh | 0,75 | Kiên |
| **4. Results & Discussion** | | | |
| 4.1 Face Verification | **Bảng 3 loss × 2 metric** (AUC, EER, TPR@FPR=1%), đường ROC chung, **giải thích vì sao model tốt nhất thắng**; kết quả test webcam | 1 | Hùng |
| 4.2 Liveness | Bảng so sánh 2 model, kết quả test ảnh in và màn hình theo điều kiện ánh sáng | 0,75 | Hiếu |
| 4.3 Emotion | Bảng 2 model, accuracy, confusion matrix, phân tích lớp khó (disgust, fear) | 0,75 | Hưng |
| 4.4 System Performance | FPS, độ trễ từng module, kết quả test plan toàn hệ thống | 0,25 | Kiên (+ test plan của Hưng) |
| 4.5 Limitations & Ethics | Domain gap, thiên lệch dataset, quyền riêng tư, giám sát cảm xúc | 0,5 | Hưng |
| **5. Conclusion & Future Work** | | 0,25 | Kiên |
| **References** | APA 7 (hoặc chuẩn mà môn học yêu cầu) | 0,5 | Mỗi người tự thêm nguồn của mình |
| | | **≈ 12** | **Kiên biên tập toàn bộ** |

### 1.2 Mẹo để đạt điểm cao phần report

Tiêu chí chấm nhấn mạnh **"quality of explanation, organization, and justification of key design decisions"**:

| Thay vì viết… | Hãy viết… |
|---|---|
| "We used ResNet-18." | "We chose ResNet-18 because it is accurate enough for 112×112 faces and still runs at ≥ 10 FPS on a laptop CPU, which the real-time requirement needs (Table X)." |
| "ArcFace got the best AUC." | "ArcFace achieved the highest AUC (0.95 vs 0.91 for Softmax) because its additive angular margin explicitly enforces inter-class separation on the hypersphere, which matches the cosine metric used at test time." |
| "Triplet did not work well." | "Triplet loss converged slowly and collapsed with random sampling (AUC 0.70); batch-hard mining improved AUC to 0.88, but it remained below ArcFace because …" |

**Mỗi con số trong report phải truy được về `results/tables/` hoặc `experiments.csv`.**

### 1.3 Bộ hình và bảng tối thiểu

- [ ] Hình 1: sơ đồ pipeline (Kiên)
- [ ] Hình 2: đường ROC của 3 loss trên cùng một biểu đồ (Hùng)
- [ ] Hình 3: loss curve train/val của các model chính (mỗi người)
- [ ] Hình 4: confusion matrix của emotion (Hưng)
- [ ] Hình 5: ảnh chụp GUI với chú thích các thành phần (Kiên)
- [ ] Hình 6: ví dụ phát hiện spoof thành công và thất bại (Hiếu)
- [ ] Bảng 1: siêu tham số của mọi model
- [ ] Bảng 2: kết quả Face Verification (3 × 2)
- [ ] Bảng 3: kết quả Anti-Spoofing
- [ ] Bảng 4: kết quả Emotion

> Kiên cung cấp `plot_style.py` và gom mọi hình/bảng vào `results/` trước T4 18/11 để mọi biểu đồ có cùng font, màu, kích thước. Report trông chuyên nghiệp hơn hẳn khi các hình đồng bộ.

---

## 2. Individual report (≤ 5 trang, mỗi người)

| Mục | Nội dung | Trang |
|---|---|---|
| 1. Contributions | Liệt kê cụ thể (file, tính năng, thí nghiệm). Có thể dẫn link commit/PR | 0,75 |
| 2. Key Methods | Giải thích kỹ thuật chính bằng lời của mình, kèm công thức loss | 1,5 |
| 3. Challenges & Solutions | 2–3 vấn đề thật đã gặp: triệu chứng → nguyên nhân → cách xử lý → kết quả | 1 |
| 4. Innovative Feature | **Lý do** (giá trị cho doanh nghiệp), **phương pháp/model**, **cách xây dựng và train**, **kết quả đánh giá**, hạn chế | 1,5 |
| 5. Reflection | Học được gì, nếu làm lại sẽ làm khác thế nào | 0,25 |

> Innovation chiếm **10 điểm cá nhân**. Phần 4 cần có **số liệu đánh giá**, ví dụ: "AUC trên ảnh đeo khẩu trang tăng từ 0,72 lên 0,86".

---

## 3. Video demo (5–10 phút, một lần quay liên tục)

### 3.1 Yêu cầu bắt buộc từ đề bài

- [ ] Dài 5–10 phút → **nhắm 8–9 phút**, để có dư phòng khi nói chậm
- [ ] Demo **tất cả** chức năng
- [ ] **Mỗi người nói thời lượng gần bằng nhau** (khoảng 2 phút)
- [ ] **Mặt người nói phải hiện rõ** khi đang nói
- [ ] **Một lần quay liên tục**: không cắt, không chỉnh sửa, không hậu kỳ
- [ ] Upload YouTube (Unlisted) hoặc OneDrive, **mở được bằng cửa sổ ẩn danh**

### 3.2 Cách quay đề xuất

- Dùng **OBS Studio** (miễn phí) **quay màn hình** máy chạy app.
- Cửa sổ app đã hiện hình webcam, nên **người đứng trước webcam vừa là người nói vừa là người được demo**. Điều kiện "mặt hiện rõ khi nói" được đáp ứng tự nhiên.
- **Không** để OBS dùng webcam cùng lúc với app: hai chương trình tranh nhau camera sẽ gây lỗi.
- Micro: dùng tai nghe có mic, hoặc một micro chung đặt gần webcam.
- Chuẩn bị trước: ảnh in A4 (để demo spoof), điện thoại hiện ảnh của một thành viên, **database trống** (xoá `app_data/`).

### 3.3 Kịch bản mẫu (khoảng 8 phút 30 giây)

| Thời gian | Người | Nội dung | Chức năng được demo |
|---|---|---|---|
| 0:00–2:00 | **Kiên** | Giới thiệu nhóm, pipeline (1 slide trên màn hình), giao diện. **Đăng ký Kiên là nhân viên mới** → nhận diện lại thành công | GUI, đăng ký, ghi điểm danh |
| 2:00–4:15 | **Hùng** | Giải thích ngắn detection, 3 cách train và kết quả AUC. **Hùng đứng vào khung hình khi chưa đăng ký** → hệ thống mời đăng ký → đăng ký → nhận diện đúng. **Innovation** (A: đeo khẩu trang vẫn nhận diện đúng · B: cập nhật template) | Detection, nhận diện, người lạ |
| 4:15–6:15 | **Hiếu** | Giải thích anti-spoofing. **Giơ ảnh in** → SPOOF. **Giơ điện thoại có ảnh** → SPOOF. Mặt thật → REAL. **Innovation:** thử thách chớp mắt | Liveness, thử thách |
| 6:15–8:15 | **Hưng** | Giải thích model emotion. **Biểu cảm lần lượt**: cười, ngạc nhiên, buồn, giận → icon đổi theo. **Innovation:** mở dashboard xu hướng cảm xúc | Emotion, dashboard |
| 8:15–8:45 | **Kiên** | **Innovation:** cảnh báo người lạ + xuất báo cáo Excel. Tổng kết | Cảnh báo, báo cáo |

### 3.4 Checklist trước khi bấm quay

- [ ] Máy cắm sạc, tắt thông báo (Focus/Do Not Disturb), đóng các app không cần thiết
- [ ] App đã chạy 10 phút không lỗi trên **chính máy này**
- [ ] Ánh sáng đủ, chiếu từ phía trước mặt (không ngồi quay lưng vào cửa sổ)
- [ ] `app_data/` đã reset; danh sách người cần đăng ký sẵn sàng
- [ ] Đạo cụ: ảnh in, điện thoại hiện ảnh (độ sáng tối đa), khẩu trang
- [ ] Mỗi người thuộc lời thoại của mình, đã tập ít nhất 2 lần
- [ ] OBS: đúng màn hình, đúng micro, đủ dung lượng ổ cứng
- [ ] **Nếu lỗi giữa chừng → dừng, quay lại TỪ ĐẦU** (không được cắt ghép)

---

## 4. Checklist nộp bài (hạn T7 28/11, nộp trước 12:00)

| # | Sản phẩm | Ai nộp | Kiểm tra |
|---|---|---|---|
| 1 | **Source code** (.zip của nhánh `main`, **không** kèm data/weights nặng; có `README.md` hướng dẫn chạy và link Drive tới weights) | Kiên | Giải nén vào thư mục mới → làm theo README → chạy được |
| 2 | **Group report** (PDF) | Kiên | ≤ 12 trang, đủ Methodology/Results/Discussion, hình rõ nét |
| 3 | **Link video** | Kiên | Mở bằng cửa sổ ẩn danh xem được |
| 4 | **Individual report** (PDF) | **Mỗi người** | ≤ 5 trang |
| 5 | **Peer evaluation form** | **Mỗi người** | Đánh giá trung thực; bảng khối lượng ở `02_TIMELINE_4_TUAN.md` mục 4 là cơ sở |

---

## 5. Chuẩn bị phỏng vấn tuần 12 (10 điểm cá nhân)

Phỏng vấn hỏi *"mainly about your project and the methods used"*, và **có thể điều chỉnh cả điểm tổng**. Mỗi người phải trả lời được **câu hỏi chung** và **câu hỏi về phần của mình**. Ngoài ra nên trả lời được ở mức cơ bản câu hỏi về **phần của người khác** (nhờ buổi giảng chéo T6 20/11).

### 5.1 Câu hỏi chung (ai cũng phải trả lời được)

1. Face classification khác face verification thế nào? Vì sao verification là bài toán open-set?
2. Face embedding là gì? Vì sao không so sánh trực tiếp pixel?
3. Vẽ và giải thích kiến trúc hệ thống của nhóm.
4. Đường ROC vẽ cái gì? AUC = 0,95 nghĩa là gì?
5. Cosine similarity khác Euclidean distance thế nào? Khi embedding đã chuẩn hoá L2 thì hai thước đo liên hệ với nhau ra sao? (Gợi ý: ‖a−b‖² = 2 − 2·cos(a,b))
6. Ngưỡng nhận diện được chọn thế nào? Tăng ngưỡng thì điều gì xảy ra?
7. Transfer learning và fine-tuning khác nhau thế nào? Nhóm đã fine-tune những lớp nào? Vì sao điều này **không vi phạm** quy định "không dùng model pre-trained nguyên vẹn"?
8. Hệ thống xử lý người chưa đăng ký thế nào?
9. Hạn chế lớn nhất của hệ thống là gì? Nếu có thêm 1 tháng, nhóm sẽ cải thiện gì?

### 5.2 Câu hỏi riêng

Xem mục **"Chuẩn bị phỏng vấn"** ở cuối file của từng người trong `docs/members/`.
