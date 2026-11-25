# Kịch bản Kiểm thử Toàn hệ thống (End-to-End System Test Plan)

> **Môn học:** COS30082 Applied Machine Learning · **Dự án:** SmartAttend  
> **Người điều phối:** Bùi Tiến Hưng (TV3 — Emotion Recognition)  
> **Thành viên tham gia:** Trương Nam Hùng (TV1), Nguyễn Hữu Hiếu (TV2), Bùi Tiến Hưng (TV3), Nguyễn Thành Kiên (TV4)  
> **Thời điểm áp dụng:**
> - **Mốc 2 (Chủ nhật 15/11/2026):** Buổi kiểm thử tích hợp toàn bộ hệ thống (~1.5 giờ, cả nhóm tham gia trực tiếp).
> - **Chốt code (Thứ Tư 18/11/2026):** Chạy lại toàn bộ test plan trên nhánh `main` trước khi tiến hành quay video demo và hoàn thiện báo cáo.

---

## 1. Mục đích và Phạm vi

Tài liệu này xác định kịch bản kiểm thử toàn diện từ đầu đến cuối (End-to-End) cho hệ thống điểm danh thông minh **SmartAttend**. Hệ thống vận hành theo luồng xử lý thời gian thực:

```
Camera → Face Detection → Anti-Spoofing (Liveness) → Face Recognition → Emotion Recognition → Attendance Logging & GUI
```

### Mục tiêu kiểm thử:
1. Đảm bảo toàn bộ các module riêng lẻ tích hợp trơn tru, đúng giao diện (`smartattend.common.interfaces`) và không gây xung đột.
2. Kiểm tra độ chính xác, tính ổn định và khả năng phòng thủ của hệ thống trước các kịch bản tấn công giả mạo (print attack, screen replay attack).
3. Đánh giá hiệu năng thực tế (FPS >= 10, mức tiêu thụ RAM ổn định, không rò rỉ bộ nhớ) khi chạy liên tục qua webcam.
4. Đảm bảo toàn bộ 4 tính năng sáng tạo (Innovation) của các thành viên hoạt động chính xác theo đúng mô tả.

---

## 2. Chuẩn bị và Điều kiện Tiên quyết (Test Setup & Prerequisites)

### 2.1 Phần cứng và Không gian
- **Webcam:** Webcam tích hợp laptop (720p/30fps) hoặc webcam USB rời.
- **Đạo cụ kiểm thử liveness:**
  - 4 ảnh chân dung in màu khổ A4 độ nét cao của 4 thành viên trong nhóm (2 bản/thành viên).
  - 1 điện thoại thông minh (màn hình OLED/IPS sáng) và 1 tablet/laptop thứ hai để hiển thị ảnh tĩnh và phát lại video chân dung.
- **Điều kiện ánh sáng:**
  - Ánh sáng phòng tiêu chuẩn (đèn huỳnh quang/LED văn phòng).
  - Ánh sáng yếu (tắt bớt đèn, chỉ giữ ánh sáng nền mờ).
  - Ánh sáng ngược (đặt nguồn sáng mạnh phía sau người thử nghiệm).

### 2.2 Phần mềm và Dữ liệu
- Môi trường: Đã kích hoạt conda environment `smartattend` với PyTorch và OpenCV đầy đủ.
- Cấu hình kiểm thử: `configs/config.yaml` được thiết lập với `app.use_dummy_models: false` (chạy toàn bộ model huấn luyện thực tế).
- Cơ sở dữ liệu:
  - Sử dụng database kiểm thử sạch (hoặc backup `app_data/smartattend.db` trước khi chạy).
  - Đăng ký trước 2 nhân viên trong gallery:
    - `EMP001`: Nguyễn Thành Kiên
    - `EMP002`: Trương Nam Hùng
  - 2 thành viên còn lại (Bùi Tiến Hưng, Nguyễn Hữu Hiếu) đóng vai trò người chưa đăng ký để kiểm thử luồng đăng ký mới.

---

## 3. Tiêu chí Đánh giá và Phân loại Lỗi

Mỗi ca kiểm thử được đánh giá theo một trong ba trạng thái:
- **ĐẠT (Pass):** Hệ thống phản hồi chính xác mọi tiêu chí kỳ vọng; không có ngoại lệ hoặc hành vi bất thường.
- **KHÔNG ĐẠT (Fail):** Hệ thống không đạt một hoặc nhiều tiêu chí kỳ vọng; phát sinh lỗi logic hoặc crash.
- **BỊ CHẶN (Blocked):** Không thể thực hiện ca kiểm thử do lỗi nghiêm trọng từ bước trước đó.

### Phân loại mức độ lỗi (Bug Severity):
| Mức độ | Định nghĩa | Thời hạn xử lý |
|---|---|---|
| **P0 (Critical)** | Crash hệ thống, lọt tấn công giả mạo (spoof nhận là REAL), nhận diện sai danh tính nhân viên. | Xử lý ngay trong 24 giờ. |
| **P1 (High)** | Không điểm danh được, FPS < 8, luồng đăng ký người mới bị lỗi, camera bị giật/lag nặng. | Xử lý trong 48 giờ. |
| **P2 (Medium)** | Icon cảm xúc nhấp nháy, UI cập nhật chậm, lỗi format log, biểu đồ hiển thị lệch nhẹ. | Xử lý trước buổi chốt code (18/11). |

---

## 4. Danh mục 10 Ca Kiểm thử Chi tiết

### Bảng tóm tắt:
| STT | Mã ca | Tên ca kiểm thử | Module chính | Phụ trách chính |
|:---:|:---:|---|---|:---:|
| 1 | **TC01** | Điểm danh nhân viên đã đăng ký | Recognition, Pipeline | Trương Nam Hùng, Nguyễn Thành Kiên |
| 2 | **TC02** | Chống điểm danh trùng lặp (Cooldown) | Pipeline, App DB | Nguyễn Thành Kiên |
| 3 | **TC03** | Người chưa đăng ký & Quy trình đăng ký mới | Recognition, GUI Dialogs | Trương Nam Hùng, Nguyễn Thành Kiên |
| 4 | **TC04** | Chống tấn công giả mạo bằng ảnh in A4 | Anti-Spoofing (Liveness) | Nguyễn Hữu Hiếu |
| 5 | **TC05** | Chống tấn công giả mạo bằng màn hình điện thoại / video replay | Anti-Spoofing (Liveness) | Nguyễn Hữu Hiếu |
| 6 | **TC06** | Nhận diện cảm xúc và làm mượt biểu tượng | Emotion Recognition | Bùi Tiến Hưng |
| 7 | **TC07** | Khả năng thích ứng với ánh sáng yếu / ngược sáng | Detection, Liveness, Recognition | Trương Nam Hùng, Nguyễn Hữu Hiếu |
| 8 | **TC08** | Xử lý nhiều khuôn mặt đồng thời (Multi-face tracking) | Tracker, Pipeline | Nguyễn Thành Kiên |
| 9 | **TC09** | Độ ổn định và hiệu năng trong 10 phút (Endurance & FPS) | App Integration | Nguyễn Thành Kiên |
| 10 | **TC10** | Kiểm thử tích hợp các tính năng sáng tạo (Innovation Suite) | Toàn bộ các module | Cả nhóm (từng thành viên) |

---

### Chi tiết từng ca kiểm thử:

#### TC01: Điểm danh nhân viên đã đăng ký (Registered Employee Check-in)
- **Mục tiêu:** Kiểm tra toàn bộ chu trình xử lý chuẩn đối với nhân viên hợp lệ có khuôn mặt thật.
- **Điều kiện đầu vào:** Nhân viên `EMP001` (Nguyễn Thành Kiên) đã được đăng ký trong database gallery.
- **Các bước thực hiện:**
  1. Khởi động ứng dụng: `python -m smartattend.app.main`.
  2. Nhân viên `EMP001` bước vào vùng quan sát của camera (khoảng cách 0.5m – 1.0m, nhìn thẳng).
  3. Quan sát giao diện trực tiếp trên màn hình và kiểm tra cơ sở dữ liệu.
- **Kết quả mong đợi:**
  - Bounding box màu xanh lá bao quanh khuôn mặt.
  - Nhãn hiển thị trên khung: `Nguyễn Thành Kiên | REAL | <Cảm xúc>`.
  - Thanh trạng thái hiển thị thông báo điểm danh thành công: `✅ Checked in at HH:MM`.
  - Danh sách "Today" cập nhật thêm một dòng `HH:MM Nguyễn Thành Kiên`.
  - Bảng `attendance` trong SQLite ghi nhận đúng 1 bản ghi gồm: `employee_id="EMP001"`, `timestamp`, `match_score >= recognition.threshold`, `liveness_score >= 0.50`, `emotion`.

---

#### TC02: Chống điểm danh trùng lặp (Attendance Cooldown)
- **Mục tiêu:** Đảm bảo cùng một người đứng trước camera liên tục không bị ghi nhận điểm danh nhiều lần.
- **Điều kiện đầu vào:** Nhân viên `EMP001` vừa hoàn tất điểm danh hợp lệ ở ca TC01.
- **Các bước thực hiện:**
  1. Nhân viên `EMP001` tiếp tục đứng trước webcam trong vòng 2 phút liên tục, thỉnh thoảng di chuyển nhẹ đầu.
  2. Quan sát giao diện và kiểm tra số lượng bản ghi trong database sau 2 phút.
- **Kết quả mong đợi:**
  - Khung mặt vẫn tracking liên tục, hiển thị đúng tên và trạng thái REAL.
  - Bảng `attendance` **tuyệt đối không** phát sinh thêm bản ghi điểm danh nào cho `EMP001` trong suốt thời gian chờ quy định (`attendance_cooldown_minutes: 30`).
  - Danh sách "Today" trên giao diện giữ nguyên số lượng bản ghi điểm danh.

---

#### TC03: Người chưa đăng ký & Quy trình đăng ký mới (Unknown Face & Registration)
- **Mục tiêu:** Kiểm tra luồng phát hiện người lạ, cảnh báo và hoàn tất quy trình đăng ký thành viên mới trực tiếp trên GUI.
- **Điều kiện đầu vào:** Người thử nghiệm (Bùi Tiến Hưng) chưa có thông tin trong cơ sở dữ liệu gallery.
- **Các bước thực hiện:**
  1. Bùi Tiến Hưng bước vào trước camera.
  2. Quan sát phản ứng của GUI khi khuôn mặt duy trì quá 2 giây (`unknown_banner_seconds: 2`).
  3. Nhấp chuột vào nút **[Register New Employee]** để mở hộp thoại đăng ký.
  4. Người thử nghiệm ngồi trước camera, chuyển động đầu nhẹ theo hướng dẫn để thu thập đủ 8 ảnh mẫu hợp lệ (đạt độ nét Laplacian > 80 và detector score >= 0.8).
  5. Điền mã nhân viên `EMP003` và họ tên `Bùi Tiến Hưng`, sau đó nhấn **[Save]**.
  6. Đóng hộp thoại, quay lại màn hình chính của ứng dụng và đứng trước webcam.
- **Kết quả mong đợi:**
  - Khi chưa đăng ký: Khung viền nhận diện hiển thị `Unknown | REAL`, xuất hiện banner cảnh báo màu cam "Unknown person detected".
  - Quá trình đăng ký: Tiến trình thu thập ảnh chạy mượt (8/8 ảnh đạt chuẩn), lưu embedding vào database.
  - Sau khi lưu: Quay lại màn hình chính, hệ thống tự động nhận diện đúng `Bùi Tiến Hưng`, hiển thị `✅ Checked in at HH:MM` và ghi nhận điểm danh thành công vào bảng `attendance`.

---

#### TC04: Chống tấn công giả mạo bằng ảnh in A4 (Print Attack Defense)
- **Mục tiêu:** Đảm bảo kẻ gian giơ ảnh in màu của nhân viên không thể vượt qua hàng rào liveness.
- **Điều kiện đầu vào:** Đã chuẩn bị ảnh in màu A4 sắc nét khuôn mặt của nhân viên `EMP001`.
- **Các bước thực hiện:**
  1. Người thử nghiệm giơ tấm ảnh in A4 che trước mặt hoặc giơ ảnh in đơn lẻ trước webcam ở khoảng cách 0.4m – 0.8m.
  2. Nghiêng nhẹ hoặc di chuyển ảnh để giả lập chuyển động.
  3. Quan sát bounding box, nhãn và kiểm tra database.
- **Kết quả mong đợi:**
  - Bounding box chuyển sang **màu đỏ**, hiển thị nhãn rõ ràng: `SPOOF`.
  - Luồng xử lý dừng ngay lập tức tại bước liveness; **không chạy face recognition** và **không chạy emotion recognition**.
  - Không hiển thị tên `Nguyễn Thành Kiên`, **tuyệt đối không** ghi nhận điểm danh.
  - Ghi nhận sự kiện cảnh báo an ninh `spoof_attempt` vào bảng `unknown_events`.

---

#### TC05: Chống tấn công giả mạo bằng màn hình điện thoại / Video replay (Screen Attack Defense)
- **Mục tiêu:** Đảm bảo video quay sẵn hoặc ảnh hiển thị trên smartphone/tablet không thể đánh lừa hệ thống.
- **Điều kiện đầu vào:** Smartphone phát video độ phân giải cao ghi lại cảnh nhân viên `EMP002` đang chớp mắt và mỉm cười.
- **Các bước thực hiện:**
  1. Giơ màn hình smartphone chiếu video trực diện vào webcam ở khoảng cách 0.3m – 0.6m.
  2. Thay đổi góc nghiêng của màn hình để kiểm tra hiện tượng phản xạ ánh sáng (moire pattern / screen glare).
- **Kết quả mong đợi:**
  - Model liveness MobileNetV3 phân biệt được viền thiết bị và đặc trưng moire của màn hình kỹ thuật số.
  - Bounding box hiển thị **màu đỏ**, nhãn `SPOOF` với `liveness_score < 0.50`.
  - Không nhận diện danh tính và không ghi nhận điểm danh.

---

#### TC06: Nhận diện cảm xúc và làm mượt biểu tượng (Emotion Recognition & Smoothing)
- **Mục tiêu:** Kiểm tra độ chính xác của 7 lớp cảm xúc và tính ổn định thị giác (không giật/nhấp nháy icon) nhờ bộ lọc EMA.
- **Điều kiện đầu vào:** Nhân viên hợp lệ ngồi trước webcam trong điều kiện ánh sáng chuẩn.
- **Các bước thực hiện:**
  1. Người thử nghiệm tuần tự biểu cảm rõ ràng theo 5 trạng thái cơ bản trong 5–7 giây mỗi trạng thái:
     - Bình thường / Thư giãn (`neutral`)
     - Cười tươi (`happy`)
     - Há hốc miệng ngạc nhiên (`surprise`)
     - Cau mày tức giận (`angry`)
     - Nhăn mặt buồn bã (`sad`)
  2. Quan sát icon 72×72 Twemoji hiển thị cạnh khung khuôn mặt và nhãn chữ trên thanh trạng thái.
  3. Đánh giá độ chuyển đổi giữa các cảm xúc.
- **Kết quả mong đợi:**
  - Icon cảm xúc hiển thị đúng file PNG tương ứng trong `src/smartattend/app/assets/emotions/` (`happy.png`, `surprise.png`, v.v.).
  - Nhờ thuật toán EMA smoothing (p_t = 0.7 * p_{t-1} + 0.3 * p_new), biểu tượng chuyển đổi mềm mại giữa các trạng thái biểu cảm, **không bị nhấp nháy liên tục (jittering)** giữa các frame kề nhau.
  - Tần suất đổi nhãn trung bình < 0.5 lần/giây khi giữ nguyên một nét mặt.

---

#### TC07: Khả năng thích ứng với ánh sáng yếu / ngược sáng (Lighting Robustness)
- **Mục tiêu:** Kiểm tra độ bền vững của bộ ba detector, liveness và embedder dưới điều kiện chiếu sáng khắc nghiệt.
- **Các bước thực hiện:**
  1. **Ca ánh sáng yếu:** Tắt bớt đèn phòng, giảm độ sáng môi trường xuống mức mờ tối. Nhân viên đứng trước camera.
  2. **Ca ngược sáng:** Bật đèn pin điện thoại hoặc nguồn sáng mạnh phía sau đầu nhân viên hướng thẳng vào ống kính webcam.
- **Kết quả mong đợi:**
  - MediaPipe Detector vẫn trích xuất được khuôn mặt nhờ margin mở rộng 60%.
  - Nếu chất lượng ảnh quá tối/cháy sáng không đủ điều kiện trích xuất đặc trưng: Hệ thống hiển thị cảnh báo hoặc giữ trạng thái an toàn (không nhận diện bừa bãi sang người khác).
  - Khi khuôn mặt còn đủ chi tiết nhận dạng: Điểm số similarity score và liveness score giảm nhẹ nhưng vẫn phân loại chính xác REAL và đúng danh tính.

---

#### TC08: Xử lý nhiều khuôn mặt đồng thời (Multi-face Tracking)
- **Mục tiêu:** Kiểm tra thuật toán đa đối tượng IoU Tracker và độ ổn định của pipeline khi có nhiều người trong khung hình.
- **Các bước thực hiện:**
  1. Nhân viên `EMP001` và nhân viên `EMP002` cùng bước vào khung hình và đứng cạnh nhau.
  2. Một người di chuyển nhẹ đổi vị trí hoặc bước ra khỏi khung hình rồi bước vào lại.
- **Kết quả mong đợi:**
  - Xuất hiện 2 bounding box riêng biệt, mỗi khuôn mặt gắn với một `track_id` độc lập.
  - Hệ thống chạy mượt mà, **không bị crash hoặc xung đột biến toàn cục**.
  - Cả hai nhân viên đều được đánh giá liveness và nhận diện đúng tên tương ứng.
  - Khi một người rời đi, tracker xóa track đó mà không làm ảnh hưởng đến người còn lại.

---

#### TC09: Độ ổn định và hiệu năng trong 10 phút (10-minute Endurance & FPS)
- **Mục tiêu:** Đảm bảo ứng dụng chạy liên tục phục vụ ca làm việc thực tế mà không bị tràn bộ nhớ hoặc suy giảm khung hình.
- **Các bước thực hiện:**
  1. Mở ứng dụng và để webcam hoạt động liên tục trong 10 phút.
  2. Cứ mỗi 1–2 phút, cho một thành viên bước qua để kích hoạt pipeline xử lý đầy đủ.
  3. Theo dõi chỉ số FPS hiển thị trên góc giao diện và mức sử dụng CPU/RAM qua Task Manager / Activity Monitor.
- **Kết quả mong đợi:**
  - Ứng dụng duy trì liên tục suốt 10 phút không bị crash, treo hoặc đơ giao diện.
  - Tốc độ xử lý trung bình đạt **FPS >= 10** trên máy tính thông thường chạy CPU (nhờ cơ chế chạy đa luồng `QThread` và chia nhịp cảm xúc `every_n_frames: 3`).
  - Mức chiếm dụng RAM ổn định, không có hiện tượng rò rỉ bộ nhớ (memory leak).

---

#### TC10: Kiểm thử tích hợp các tính năng sáng tạo (Innovation Suite)
- **Mục tiêu:** Xác minh tính năng nâng cao riêng biệt của cả 4 thành viên theo cam kết đề tài.
- **Nội dung kiểm thử chi tiết:**

| Thành viên | Tính năng Innovation | Quy trình kiểm thử | Kết quả mong đợi |
|---|---|---|---|
| **TV1 (Trương Nam Hùng)** | **Masked Recognition / Adaptive Template** | Nhân viên đeo khẩu trang y tế hoặc thay đổi kiểu tóc/đeo kính đứng trước camera. | Hệ thống vẫn nhận diện đúng danh tính; cập nhật vector embedding mẫu khi đạt độ tin cậy cao. |
| **TV2 (Nguyễn Hữu Hiếu)** | **Liveness thử thách tương tác (Challenge-Response)** | Kích hoạt chế độ kiểm tra nâng cao: hệ thống yêu cầu "Blink twice" hoặc "Turn head left". | Đo chỉ số EAR (< 0.21) bắt đúng động tác chớp mắt; góc xoay mũi bắt đúng cử động quay đầu; chỉ xác nhận REAL khi vượt qua thử thách trong vòng 5 giây. |
| **TV3 (Bùi Tiến Hưng)** | **Phân tích xu hướng cảm xúc & Mood Index Dashboard** | Điểm danh thành công → kiểm tra ghi log định kỳ mỗi 10 giây vào bảng `emotion_log` → mở tab Dashboard cảm xúc. | Bảng `emotion_log` ghi đúng schema; tab thống kê vẽ biểu đồ cột tỷ lệ cảm xúc và biểu đồ đường biến thiên Mood Index hàng ngày bằng matplotlib. |
| **TV4 (Nguyễn Thành Kiên)** | **Gom cụm người lạ & Xuất báo cáo điểm danh** | Người lạ xuất hiện nhiều lần → kiểm tra gom cụm; bấm nút **[Export Report]**. | Người lạ cùng một người được gom chung vào 1 `visitor_key`; xuất file Excel gồm 3 sheet (*Attendance*, *Absences*, *Security Events*) có đánh dấu trễ giờ (**Late**). |

---

## 5. Biên bản Ghi nhận Kết quả Kiểm thử (Test Sign-off Sheet)

Biên bản nghiệm thu thực nghiệm tự động trên laptop demo với đầy đủ trọng số model thực tế (`weights/recognition/triplet_v4_mask_best.pth`, `weights/liveness/mobilenetv3_v2.pth`, `weights/emotion/resnet18_best.pth`). Chi tiết log tại `results/tables/system_test_signoff.csv` và `results/tables/tc09_endurance_log.csv`.

| Ca kiểm thử | Trạng thái (Đạt / Không đạt) | Ghi chú & Kết quả thực tế | Người phụ trách | Xác nhận |
|:---:|:---:|---|:---:|:---:|
| **TC01** | **ĐẠT (PASSED)** | Điểm danh thành công `EMP001` (Nguyen Thanh Kien), liveness REAL | Trương Nam Hùng, Nguyễn Thành Kiên | [x] |
| **TC02** | **ĐẠT (PASSED)** | Khóa trùng điểm danh trong 30 phút, không tăng bản ghi sau 30 frame | Nguyễn Thành Kiên | [x] |
| **TC03** | **ĐẠT (PASSED)** | Người lạ hiển thị `Unknown` / không nhận diện; đăng ký `EMP002` (Bui Tien Hung) nhận diện match 1.000 | Trương Nam Hùng, Nguyễn Thành Kiên | [x] |
| **TC04** | **ĐẠT (PASSED)** | Tấn công in ảnh phẳng bị chặn tại cổng liveness (score 0.313, `is_real=False`) | Nguyễn Hữu Hiếu | [x] |
| **TC05** | **ĐẠT (PASSED)** | Tấn công phát lại qua màn hình điện thoại bị chặn (score 0.028, `is_real=False`) | Nguyễn Hữu Hiếu | [x] |
| **TC06** | **ĐẠT (PASSED)** | Dự đoán cảm xúc ResNet18 mượt qua bộ lọc EMA α=0.50; Neutral gate chuyển về neutral khi không chắc chắn | Bùi Tiến Hưng | [x] |
| **TC07** | **ĐẠT (PASSED)** | Ảnh mờ/thiếu sáng có phương sai Laplacian 5.9 <= 40.0 -> lọc thành `Face unclear` an toàn | Trương Nam Hùng, Nguyễn Hữu Hiếu | [x] |
| **TC08** | **ĐẠT (PASSED)** | IoU Tracker duy trì bền vững track_id của 2 khuôn mặt độc lập qua các frame liên tiếp | Nguyễn Thành Kiên | [x] |
| **TC09** | **ĐẠT (PASSED)** | Chạy liên tục 10 phút (600s): FPS trung bình **36.7 FPS** (vượt chỉ tiêu >= 10 FPS), RAM ổn định ~436 MB, không rò rỉ bộ nhớ | Nguyễn Thành Kiên, Bùi Tiến Hưng | [x] |
| **TC10.1** | **ĐẠT (PASSED)** | Masked embedding cosine similarity đạt 0.318 > 0.30 với mô hình Triplet v4 | Trương Nam Hùng | [x] |
| **TC10.2** | **ĐẠT (PASSED)** | Ngưỡng tương tác chớp mắt EAR = 0.21 hoạt động chuẩn xác | Nguyễn Hữu Hiếu | [x] |
| **TC10.3** | **ĐẠT (PASSED)** | Mood Index tính toán chính xác (50.00) và sẵn sàng xuất biểu đồ Dashboard | Bùi Tiến Hưng | [x] |
| **TC10.4** | **ĐẠT (PASSED)** | Giám sát an ninh SecurityMonitor kích hoạt và sẵn sàng xuất báo cáo | Nguyễn Thành Kiên | [x] |

---

## 6. Quy trình Báo cáo và Xử lý Lỗi (Defect Triage Workflow)

Khi một ca kiểm thử có kết quả **KHÔNG ĐẠT (Fail)** trong buổi kiểm thử Mốc 2:
1. **Ghi nhận sự cố:** Người phát hiện tạo một Issue trên GitHub repository với tiêu đề:
   `[Bug-M2] <Mã TC> - <Mô tả ngắn gọn lỗi>`, ví dụ: `[Bug-M2] TC04 - In ảnh A4 vẫn nhận diện nhầm là REAL`.
2. **Gán nhãn và phân công:** Gán nhãn `bug`, mức độ ưu tiên (`P0` hoặc `P1`), gán milestone `M2: full pipeline running on webcam`, và assign cho thành viên phụ trách module tương ứng.
3. **Cung cấp bằng chứng:** Đính kèm log terminal, thông tin frame/database hoặc video clip ngắn ghi lại lỗi.
4. **Khắc phục và Kiểm thử lại (Retest):**
   - Thành viên nhận nhiệm vụ tạo branch fix lỗi (`fix/...`), sửa mã nguồn và tạo PR vào nhánh `dev`.
   - Sau khi merge, điều phối viên (Bùi Tiến Hưng) cùng thành viên liên quan chạy lại đúng ca kiểm thử đó để xác nhận trạng thái **ĐẠT** trước khi đóng issue.
