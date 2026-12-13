# SmartAttend trên Arduino UNO Q

[English](README.md) | **Tiếng Việt**

Thư mục này chạy các mô hình SmartAttend trên Arduino UNO Q (4 GB). Laptop hoặc điện thoại gửi hình camera tới board qua USB hoặc Wi-Fi. Board dò mặt, kiểm tra thật/giả, nhận diện người đã đăng ký và phân loại biểu cảm, rồi hiển thị kết quả trên một trang web. Khi nhận ra một người, LED matrix chạy hiệu ứng trái tim.

App trên board tách riêng với app desktop. Nó có danh sách khuôn mặt riêng và không ghi điểm danh.

| Đường dẫn | Nội dung |
|---|---|
| `face-attend/` | App cho App Lab: `python/` (AI và web server), `assets/` (trang web), `sketch/` (LED matrix) |
| `tools/laptop_camera.py` | Gửi hình camera laptop tới board |
| `tools/export_models.py` | Chuyển weights đã huấn luyện sang ncnn cho board |
| `tools/build_release.py` | Đóng gói app và model thành một file zip |

## Cài đặt

Cần một UNO Q đã cài đặt bằng [Arduino App Lab](https://www.arduino.cc/en/software/) và đã vào Wi-Fi. Chạy các lệnh từ thư mục gốc của repo, trong [môi trường của dự án](../README.vi.md).

### 1. Tạo model cho board

File model không có trong git. Đặt các weights đã huấn luyện vào `weights/` (xem [README chính](../README.vi.md)), gồm cả `weights/emotion/mini_xception_best.pth`, rồi chuyển đổi:

```powershell
python -m pip install ncnn pnnx websockets
python uno_q/tools/export_models.py
```

Lệnh này ghi các file `.ncnn.param`, `.ncnn.bin` và `meta.json` vào `face-attend/python/models/`. Model dò mặt `detector.onnx` đã có sẵn.

### 2. Chép app lên board và chạy

```powershell
scp -r uno_q/face-attend arduino@<ip-board>:/home/arduino/ArduinoApps/
```

Trong terminal của board:

```bash
arduino-app-cli app start ~/ArduinoApps/face-attend
arduino-app-cli app logs ~/ArduinoApps/face-attend --follow
```

Lần chạy đầu cần internet để cài các gói Python. Tắt trước các app khác đang dùng cổng 7000, 7443 hoặc 8080.

Để chia sẻ một bản không cần repo này và không cần weights, đóng gói file release:

```powershell
python uno_q/tools/build_release.py 1.0.0
```

Lệnh này tạo `dist/face-attend-uno-q-v1.0.0.zip`. Nhập file đó trong Arduino App Lab, hoặc giải nén rồi chép thư mục `face-attend` lên board như trên. Chép đè lên bản cũ vẫn giữ những người đã đăng ký.

### 3. Kết nối camera

Mở `http://<ip-board>:7000`. Mỗi lúc chỉ một camera được gửi hình.

**Camera laptop qua Wi-Fi**

```powershell
python uno_q/tools/laptop_camera.py <ip-board>
```

**Camera laptop qua USB**, hình mượt hơn. Dùng `adb` trong thư mục công cụ của Arduino, rồi mở `http://127.0.0.1:7000`:

```powershell
$adb = "$env:LOCALAPPDATA\Arduino15\packages\arduino\tools\adb\32.0.0\adb.exe"
& $adb -d forward tcp:7000 tcp:7000
& $adb -d forward tcp:8080 tcp:8080
python uno_q/tools/laptop_camera.py 127.0.0.1
```

**Camera điện thoại**, điện thoại dùng cùng Wi-Fi với board:

1. Trên trang của board, mở **Use a phone as the camera** và quét mã QR.
2. Chấp nhận cảnh báo chứng chỉ. Board tự ký chứng chỉ, vì trình duyệt điện thoại chỉ cho dùng camera trên trang HTTPS.
3. Bấm **Start** và cho phép camera.

Khi board đổi sang Wi-Fi khác, khởi động lại app để mã QR có địa chỉ mới. Một số mạng khách chặn các thiết bị nói chuyện với nhau; khi đó dùng hotspot.

### 4. Đăng ký khuôn mặt

Nhập tên trên trang rồi bấm **Register face**. Board chụp 8 ảnh trong lúc người đó quay nhẹ sang trái và phải.

## Khác gì so với app desktop

- **Mạng nơ-ron:** ncnn chạy ba mạng khuôn mặt, ONNX Runtime chạy model dò mặt của MediaPipe. Phần tiền xử lý giống app desktop.
- **Lịch chạy:** dò mặt và kiểm tra thật/giả chạy ở mỗi khung được phân tích. Mỗi khung chạy tối đa một lượt nhận diện hoặc biểu cảm, nên khi nhiều người vào cùng lúc, tên có thể hiện trễ vài khung.
- **Video:** được truyền riêng với AI, còn AI luôn lấy khung mới nhất.
- **So khớp:** dùng cosine thường với ngưỡng 0,60. Trong phép thử bên dưới, cách chuẩn hóa điểm theo cohort trong code desktop gán tên cho người lạ thường xuyên hơn nhiều.

Muốn chỉnh, sửa `MATCH_THRESHOLD` và `RECOGNITION_EVERY` trong `python/pipeline.py`, hoặc đặt `EMOTION_MODEL = "mini_xception"` trong `python/main.py` để dùng mô hình biểu cảm nhanh hơn nhưng kém chính xác hơn.

## Kết quả

### Tốc độ

Số đọc trên trang của app khi dùng camera laptop qua USB:

| Số mặt | AI |
|---:|---:|
| 1 | 20,1 FPS |
| 2 | 12,3 FPS |
| 3 | 10,7 FPS |

Một điện thoại qua Wi-Fi gửi được trung vị 25 FPS (19 đến 29) trong 30 giây. AI chạy trung vị 18,6 FPS khi có một mặt.

Chuyển các mạng khuôn mặt từ ONNX Runtime sang ncnn và xếp lịch các việc nặng giúp giảm thời gian xử lý trung bình mỗi khung:

| Số mặt | Trước | Sau |
|---:|---:|---:|
| 1 | 490 ms | 47 ms |
| 2 | 810 ms | 73 ms |
| 3 | 1.136 ms | 87 ms |

Phép đo dùng 60 khung JPEG mỗi cảnh, bỏ 10 khung đầu, và gồm cả giải mã và mã hóa JPEG.

### Độ chính xác

Kết quả từ video tự quay của bốn thành viên, phát lại trên laptop qua đúng pipeline của board. Ngưỡng được chọn trên chính các video này, nên với người khác kết quả có thể kém hơn.

| Trường hợp | Kết quả |
|---|---|
| Người đã đăng ký, video khác (có cả tối và xa) | Đúng tên 1.024/2.040 khung có mặt (50,2%), Unknown 937 (45,9%), nhầm tên 25 (1,2%), báo giả 54 (2,6%) |
| Người chưa đăng ký | Bị gán tên ở 158/962 khung có mặt (16,4%) |
| Video giả mạo | Báo giả ở 753/756 khung có mặt (99,6%); một phần có thể đã dùng để huấn luyện mô hình liveness |

## Quyền riêng tư

Vector khuôn mặt lưu trên board ở `face-attend/data/gallery.npz`, không lưu ảnh. Trang web không có mật khẩu. Ai cùng mạng cũng xem được video, thêm hoặc xóa người, và gửi hình khi chưa có camera nào chạy. Chỉ dùng trên mạng tin cậy.

## File của bên thứ ba

- `python/models/detector.onnx`: model dò mặt của [MediaPipe](https://github.com/google-ai-edge/mediapipe) 0.10.21 (Apache 2.0), chuyển bằng tf2onnx
- `assets/qrcode.min.js`: [QRCode.js](https://github.com/davidshimjs/qrcodejs) ([MIT](face-attend/assets/qrcode.LICENSE.txt))
- `sketch/heart_frames.h`: từ các ví dụ của Arduino (MPL 2.0)
