# 05 — Phân công viết Group Report (bản cuối)

> **Bản chính của report:** [`docs/reports/SmartAttend_Group_Report_DRAFT.docx`](reports/SmartAttend_Group_Report_DRAFT.docx), bản Word, cả nhóm điền trực tiếp vào đây. `GROUP_REPORT.md` và ba file `*_REPORT_DRAFT.md` là bản cũ, **không sửa nữa**.
> **Giới hạn:** ≤ 12 trang ⇒ khoảng **4.300 từ chữ** + 6 bảng + 4 hình. Mỗi mục có **ngân sách từ** riêng (ở bảng mục 2 và trong khung vàng của mục đó). Bảng, chú thích hình và References không tính vào ngân sách.
> **Hạn nộp mục của mình:** **T3 24/11, 23:59**. Kiên ghép và xuất PDF ngày T4 25/11, cả nhóm đọc chéo T5 26/11 (#64), nộp T7 28/11 (#57).

---

## 1. Cách nộp phần của mình

Kiên đưa file `.docx` lên Google Drive hoặc OneDrive (thư mục `report/` của nhóm) và gửi link chỉnh sửa. Từ lúc đó **chỉ sửa trên bản online**, không sửa file trong repo, để mọi người không ghi đè nhau.

1. Tìm **khung vàng "CẦN ĐIỀN"** có tên mình. Viết nội dung ngay **dưới** khung, theo checklist ☐ trong khung.
2. Tìm các chữ **[TODO (Tên): ...]** tô vàng có tên mình: điền số liệu hoặc xác nhận, rồi xoá phần tô vàng.
3. **Chỉ sửa trong mục của mình.** Thấy lỗi ở mục khác thì để comment (Insert → Comment) cho người đó, không tự sửa.
4. Kiểm tra số từ: bôi đen phần chữ của mục mình (không tính bảng) → **Review → Word Count**. Phải nằm trong ngân sách.
5. Xong thì **xoá khung vàng** của mục mình và nhắn nhóm: "Xong mục X".
6. Hình: chèn vào đúng khung xám có tên hình đó, xoá khung xám, giữ dòng chú thích "Figure N." bên dưới.

Kiên tải bản cuối về repo (thay file `.docx` này) sau khi nộp, để lưu lại trong git.

---

## 2. Bảng phân công tổng

| Người | Mục | Ngân sách (từ) | Trạng thái hiện tại | Issue |
|---|---|---|---|---|
| **Trương Nam Hùng** | 3.2 Face Detection & Verification | 650 | 🟡 số liệu và siêu tham số đã đủ; chưa viết phần chữ | #66 |
| | 4.1 Face Verification | 280 + Bảng 3 + Hình 3 | 🟡 số liệu đã đủ; còn hoàn thiện giải thích so sánh | #66 |
| | Bảng 2, dòng "Triplet v4 + mask" | — | ✅ đã xác nhận: lr = 2×10^-5, epoch = 5, P×K = 32×4, batch = 128 | #66 |
| **Nguyễn Hữu Hiếu** | 3.3 Liveness | 420 | ✅ đã rút gọn, chỉ cần duyệt | #67 |
| | 4.2 Liveness | 280 + Bảng 4 | 🟡 còn 2 TODO xác nhận | #67 |
| **Bùi Tiến Hưng** | 3.1 Datasets & Preprocessing | 300 + Bảng 1, 2 | 🟡 Bảng 1 và 2 đã có, thiếu phần chữ | #68 |
| | 3.4 Emotion Recognition | 400 | ❌ chưa viết | #68 |
| | 4.3 Emotion | 250 + Bảng 5 + Hình 4 | ✅ đã rút gọn, còn 1 TODO | #68 |
| | 4.5 Limitations & Ethics | 230 | ✅ đã rút gọn và **sửa lại** (xem mục 4) | #68 |
| | System test (dòng cuối 4.4) | 1–2 câu | ❌ chưa có kết quả, chạy cùng Kiên | #59 |
| **Nguyễn Thành Kiên** | 1, 2, 3.5, 4.4, 5 | 200 / 380 / 300 / 110 / 130 | ✅ xong, còn Hình 1, Hình 2 | #55 |
| | Biên tập, References, xuất file nộp | — | ⏳ T4 25/11 | #43 |

---

## 3. Nội dung bắt buộc của từng mục

Tiêu chí chấm nhấn mạnh **"quality of explanation, organization, and justification of key design decisions"**: mỗi lựa chọn phải có **vì sao**, mỗi kết quả phải có **giải thích**, không chỉ liệt kê số.

### 3.1 Datasets & Preprocessing — Hưng (300 từ)
- [ ] Mỗi dataset một đoạn ngắn: **nguồn và giấy phép**, kích thước, cách chia train/val/test (số liệu đã có trong **Bảng 1**, không lặp lại trong chữ).
  - Face set của môn học (Kaggle): 4.000 người, ảnh 64×64; vì sao chỉ dùng `verification_pairs_val` để tính AUC (`verification_pairs_test` không có nhãn).
  - CelebA-Spoof subset: 2.000 / 300 / 400 người, không trùng người giữa các tập.
  - Dữ liệu tự quay: 4 người, 5–6 clip thật và 2 clip điện thoại mỗi người, **chia theo người** (NTK để riêng), vì sao không chia theo frame (rò rỉ dữ liệu).
  - FER-2013: 28.709 ảnh train / 7.178 ảnh test, **mất cân bằng lớp** (happy 25,1 %, disgust 1,5 %).
- [ ] Tiền xử lý chung: cùng một detector MediaPipe và cùng margin 60 % cho **cả dữ liệu train lẫn lúc chạy app**, rồi mỗi model tự đổi kích thước (64 / 112 / 96 / 48).
- [ ] Một câu về augmentation, trỏ tới **Bảng 2**.
- [ ] Một câu về **sự đồng ý** của 4 thành viên khi tự quay mặt.
- [ ] Kiểm tra lại số liệu trong Bảng 1 và các dòng emotion của Bảng 2.

### 3.2 Face Detection & Verification — Hùng (650 từ)
- [x] **Detection và căn chỉnh:** MediaPipe, xoay theo đường nối hai mắt, margin 60 %, **vì sao** margin phải khớp với cách crop của dataset; code dùng cùng margin cho train và app.
- [x] **Backbone:** ResNet-18 sửa cho ảnh 64×64 bằng cách bỏ max-pool; đầu ra 512 chiều, chuẩn hoá L2.
- [x] **Ba loss, mỗi loss một công thức:** Softmax (cross-entropy trên 4.000 người), Triplet (batch-hard mining, P = 32 × K = 4, margin 0.2), ArcFace (s = 30, m = 0.5). Ghi rõ mục tiêu tối ưu và ý nghĩa của từng loss cho verification.
- [x] **Cosine và Euclidean:** với embedding đã chuẩn hoá L2, cosine và Euclidean cho cùng thứ hạng và cùng AUC trên verification pairs.
- [x] **Chọn ngưỡng:** dùng FPR = 1 % trên `verification_pairs_val` làm operating point dataset; giải thích ngưỡng demo 0.50 của app khác vì kết quả webcam.
- [x] **Fine-tune khẩu trang** (innovation #16 A): mask probability = 0.5, lr = `2×10^-5`, weight decay = 0, epoch = 5, P×K = 32×4, batch = 128.
- [x] Điền dòng "Triplet v4 + mask" trong **Bảng 2**: lr = `2×10^-5`, epoch = `5`, P×K = `32×4`, batch = `128`, mask probability = `0.5`.
- [x] References: Schroff et al. (2015), Hermans et al. (2017), Deng et al. (2019), He et al. (2016), Bazarevsky et al. (2019) đã có trong danh sách của [GROUP_REPORT.md](/C:/Users/hungt/Documents/GitHub/Testing-Facial-Recognition-with-Emotion-and-Liveness/docs/reports/GROUP_REPORT.md).

### 4.1 Face Verification — Hùng (280 từ + Bảng 3 + Hình 3)
- [x] **EER của Triplet v4 + mask:** `0.09574` (Bảng 3 làm tròn `0.096`), ngưỡng tại EER `0.16652`; nguồn `results/tables/TV1/recognition_auc.csv`.
- [x] **Hình 3:** file `roc_recognition.png` trong repo đã được thay bằng bản mới khớp Word: legend Triplet (AUC = 0.963), không còn là Triplet v3.
- [x] **Giải thích so sánh Triplet và ArcFace:** Triplet v4 đạt AUC `0.9648`, trong khi ArcFace v1 đạt `0.9336`; Triplet v4 + mask giữ `0.9630`. Cần trình bày kết quả cùng điều kiện dữ liệu và không khẳng định nguyên nhân hội tụ nếu chưa có bằng chứng; nêu batch-hard metric learning phù hợp ranking hơn ArcFace trong thiết lập 64×64 này nếu phù hợp với phần train.
- [x] Dòng `euclidean_raw` (vector chưa chuẩn hoá): ArcFace giảm từ 0.934 cosine xuống 0.678 raw (−0.256); v4 + mask giảm từ 0.963 cosine xuống 0.881 raw (−0.082). Giải thích khoảng cách Euclidean nhạy vào scale của vector chưa chuẩn hoá; ranking/app dùng cosine trên embedding đã chuẩn hoá L2.
- [x] **Khẩu trang:** v4 + mask giữ AUC 0.963 trên mặt thường (baseline 0.9648, giảm 0.0018). Một ảnh đeo khẩu trang tăng từ 0.8866 lên 0.9374 (+0.0508); cả hai ảnh tăng từ 0.8717 lên 0.9209 (+0.0492). Nguồn: `results/tables/TV1/masked_auc.csv`.
- [x] **Test webcam (#22):** 40 lượt / 2 thành viên; tại ngưỡng demo 0.50: nhận đúng 57.5%, nhận nhầm người 32.5%, từ chối 10%, leave-one-out unknown được nhận 85%. Đây chỉ là proxy với 2 người, không phải thử nghiệm người lạ thực tế; ngưỡng 0.50 chưa được xác nhận an toàn cho production. Tại 0.80, sai người/unknown đều 0% nhưng chỉ nhận đúng 10%.

### 3.3 và 4.2 Liveness — Hiếu (420 + 280 từ + Bảng 4)
- [ ] Đọc lại bản đã rút gọn, sửa nếu có chỗ sai.
- [ ] **Xác nhận:** model A chỉ train trên CelebA-Spoof (không thấy dữ liệu tự quay)? Model B train trên BTH, NHH, TNH ở 224 px? Xác nhận xong thì xoá dòng TODO.
- [ ] **Một câu kết quả webcam:** thử N lần với điện thoại, bao nhiêu lần bị báo SPOOF, có lần nào điểm danh được không. Không có số thì xoá TODO.
- [ ] Không cần thêm hình. Còn chỗ thì có thể thêm ví dụ đúng/sai kèm điểm P(live).
- [ ] References: ISO/IEC 30107-3, Zhang et al. (2020), Howard et al. (2019) đã có; kiểm tra lại.

### 3.4 Emotion Recognition — Hưng (400 từ)
- [ ] **Hai model và vì sao chọn cả hai:** mini-Xception (train từ đầu, khoảng 57 k tham số, nhanh) và ResNet-18 (fine-tune, 96×96, learning rate khác nhau cho backbone và đầu ra).
- [ ] **Mất cân bằng lớp:** weighted cross-entropy, label smoothing 0.1; vì sao chọn model theo **macro-F1** chứ không theo accuracy.
- [ ] **Lúc chạy app:** crop → ảnh xám → đổi kích thước; chỉ chạy mỗi 3 frame; **EMA α = 0,5** (giá trị trong `config.yaml`, không phải 0,7/0,3 như bản nháp cũ); neutral gate 0,12. Mỗi thứ một câu giải thích vì sao.
- [ ] References: Arriaga et al. (2017) cho mini-Xception, Goodfellow et al. (2013) cho FER-2013.

### 4.3 và 4.5 — Hưng (250 + 230 từ)
- [ ] **4.3:** xác nhận số "2,1 → 0,4 lần đổi nhãn/giây" được đo với **α = 0,5**; nếu đo với giá trị khác thì đo lại hoặc bỏ số.
- [ ] **4.5 đã được sửa lại**, đọc lại và giữ đúng sự thật (xem mục 4).

### System test — Hưng điều phối, Kiên ghi kết quả
- [ ] Chạy 10 ca trong `docs/SYSTEM_TEST_PLAN.md` trên laptop demo, với model thật (v4 + mask, liveness v2).
- [ ] Ghi 1–2 câu vào cuối mục 4.4: "X/10 đạt; TC.. không đạt vì ...".

### Kiên
- [ ] **Hình 1:** sơ đồ pipeline (vẽ bằng `plot_style`).
- [ ] **Hình 2:** chụp màn hình app với model thật, có 1 người REAL hộp xanh và 1 ảnh điện thoại SPOOF hộp đỏ.
- [ ] Ghép, thống nhất văn phong, đánh số Bảng 1–6 và Hình 1–4 theo thứ tự xuất hiện, kiểm tra References (mỗi nguồn trong danh sách phải được trích trong bài và ngược lại).
- [ ] Xuất Word/PDF, kiểm tra **≤ 12 trang**.

---

## 4. Những điều KHÔNG được viết (vì code không làm)

Khi rà soát, các bản nháp cũ có những câu sai so với code. Đã sửa trong file `.docx`; đừng đưa lại:

| Câu sai trong bản nháp cũ | Sự thật |
|---|---|
| "Tự quay tấn công **ảnh in và màn hình**" | Chỉ tự quay **điện thoại**. Ảnh in và màn hình chỉ có trong CelebA-Spoof |
| "Nhân viên **opt-in**; không đồng ý thì không chạy emotion" | App **không có** cơ chế xin đồng ý |
| "`emotion_log` **tự xoá sau 30 ngày**" | **Không có** tự xoá |
| "**Không lưu ảnh** nào" | Cảnh báo bảo mật **có lưu ảnh** người lạ và ảnh tấn công vào `app_data/unknown` |
| "Quản lý chỉ xem số liệu **ẩn danh theo phòng ban**" | `emotion_log` lưu **theo từng nhân viên**; dashboard đang hiện **dữ liệu mô phỏng** |
| "Tuân thủ **EU AI Act Điều 50**" | Điều 5(1)(f) **cấm** nhận diện cảm xúc ở nơi làm việc (trừ lý do y tế hoặc an toàn). Report nói rõ đây là bản demo cho môn học |
| EMA "0,70 · p_cũ + 0,30 · p_mới" | `ema_alpha: 0.50` |
| Recognition "AUC 0.9615" (v2) hoặc "ngưỡng 0.3611" (v4) | Model app đang chạy là **v4 + mask: AUC 0.9630**. Ngưỡng app demo hiện là **0.50**; 0.33507 là ngưỡng dataset FPR=1%, còn 0.16652 là điểm EER |

**Quy tắc chung:** mỗi con số phải truy được tới một file trong `results/` hoặc `configs/`. Không chắc thì để `[TODO: ...]`, không đoán.

---

## 5. Đếm từ theo mục

Trong Word (hoặc Google Docs): bôi đen **phần chữ** của mục mình, bỏ qua bảng và chú thích hình → **Review → Word Count** (Google Docs: **Tools → Word count**). So với ngân sách ở bảng mục 2. Kiên kiểm tra lại tổng số trang (≤ 12) khi ghép ngày T4 25/11.

---

## 6. Ngoài group report: report cá nhân (#63, hạn T4 25/11, ≤ 5 trang)

Mỗi người viết riêng, tập trung vào **innovation** (10 điểm cá nhân) và **đóng góp** của mình. Innovation phải có **số liệu đánh giá**, không chỉ mô tả.

| Người | Innovation | Tình trạng | Cần có trong report cá nhân |
|---|---|---|---|
| Hùng | Nhận diện khi đeo khẩu trang (#16 A) | ✅ có model v4 + mask | AUC trên mặt đeo khẩu trang trước và sau fine-tune; ảnh minh hoạ |
| Hiếu | Liveness thử thách (#32) | 🔴 **chưa có code** | Cần quyết định ngay: làm bản tối thiểu (chớp mắt bằng EAR) hoặc đổi sang innovation khác đã có (ví dụ: phát hiện và xử lý shortcut learning bằng bezel-free test và zoom augmentation, có số liệu ở Bảng 4) |
| Hưng | Xu hướng cảm xúc và dashboard | ✅ | Cách tính Mood Index; nói rõ dashboard đang dùng dữ liệu mô phỏng |
| Kiên | Cảnh báo người lạ / spoof, History, xuất Excel (#53) | ✅ | Gom cụm visitor bằng embedding, thời gian cảnh báo, ảnh chụp màn hình |
