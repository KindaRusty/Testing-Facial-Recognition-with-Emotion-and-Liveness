# SmartAttend

[English](README.md) | **Tiếng Việt**

## Mục lục

- [Tổng quan](#tổng-quan)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
- [Cách hoạt động](#cách-hoạt-động)
- [Tài liệu](#tài-liệu)
- [Câu hỏi thường gặp và xử lý lỗi](#câu-hỏi-thường-gặp-và-xử-lý-lỗi)
- [Lưu ý khi sử dụng](#lưu-ý-khi-sử-dụng)
- [Nhóm phát triển và giấy phép](#nhóm-phát-triển-và-giấy-phép)
- [Ghi công](#ghi-công)
- [Tài liệu tham khảo](#tài-liệu-tham-khảo)

## Tổng quan

SmartAttend là ứng dụng điểm danh trên máy tính, được xây dựng cho môn COS30082 Applied Machine Learning. Ứng dụng dùng webcam để nhận diện nhân viên đã đăng ký và kiểm tra dấu hiệu giả mạo trước khi ghi điểm danh. Giao diện PyQt5 còn hiển thị dự đoán biểu cảm, cảnh báo người lạ hoặc nghi vấn giả mạo và xuất báo cáo Excel.

## Bắt đầu nhanh

Bạn cần máy tính có webcam và Conda. Môi trường của dự án dùng Python 3.11. Các lệnh bên dưới cài PyTorch bản CPU trên Windows hoặc Linux. Nếu dùng macOS, GPU NVIDIA hoặc môi trường ảo Python, xem [hướng dẫn cài đặt](docs/01_SETUP_MOI_TRUONG.md).

### 1. Cài môi trường

```bash
git clone --branch dev https://github.com/KindaRusty/Testing-Facial-Recognition-with-Emotion-and-Liveness.git smartattend
cd smartattend
conda env create -f environment.yml
conda activate smartattend
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/setup_folders.py
python scripts/check_env.py
```

Nếu đã tạo môi trường, bắt đầu từ `conda activate smartattend`. Hãy cài PyTorch trước các thư viện còn lại để chúng dùng đúng bản bạn đã chọn.

### 2. Thêm trọng số mô hình

Bảng dưới đây liệt kê các đường dẫn trong [`configs/config.yaml`](configs/config.yaml). Lấy tệp trọng số từ Google Drive của nhóm hoặc liên hệ thành viên để xin quyền truy cập. Repo cũng có sẵn [tệp trọng số liveness](liveness/mobilenetv3_v2.pth) để bạn chép vào đường dẫn tương ứng. Xem thêm [hướng dẫn về trọng số](weights/README.md).

| Mô hình | Đường dẫn |
|---|---|
| Nhận diện khuôn mặt | `weights/recognition/triplet_v4_mask_best.pth` |
| Kiểm tra liveness | `weights/liveness/mobilenetv3_v2.pth` |
| Phân loại biểu cảm | `weights/emotion/resnet18_best.pth` |

```bash
python scripts/check_models.py --strict
python scripts/check_webcam.py
```

Lệnh kiểm tra mô hình cần hiển thị `REAL` cho cả ba mô-đun. Đóng cửa sổ xem trước webcam trước khi mở ứng dụng.

### 3. Mở ứng dụng và điểm danh

Chạy lệnh sau từ thư mục gốc của repo để mở ứng dụng.

```bash
python -m smartattend.app.main
```

Bấm **Register** và làm theo hướng dẫn chụp ảnh. Sau khi đăng ký, nhìn vào webcam đến khi ứng dụng ghi điểm danh, rồi mở **History** để xem bản ghi. Mục **Dashboard** hiển thị xu hướng biểu cảm, còn **Export report** xuất tệp Excel.

## Cách hoạt động

![Sơ đồ SmartAttend từ webcam qua phát hiện, theo dõi, kiểm tra liveness, nhận diện và dự đoán biểu cảm đến lưu điểm danh, xem lịch sử, bảng thống kê và xuất Excel](docs/assets/smartattend-workflow.svg)

Ứng dụng bỏ qua nhận diện và dự đoán biểu cảm khi khuôn mặt bị phân loại là `SPOOF`. Với khuôn mặt vượt qua bước liveness, ứng dụng đối chiếu với dữ liệu nhân viên đã đăng ký. Bản ghi điểm danh chỉ được tạo khi danh tính ổn định qua nhiều khung hình và đã qua thời gian chờ giữa hai lần điểm danh. Người lạ và các trường hợp nghi ngờ giả mạo đều có thể kích hoạt cảnh báo.

## Tài liệu

| Chủ đề | Tài liệu |
|---|---|
| Cài đặt trên Windows, macOS hoặc Linux | [Hướng dẫn cài môi trường](docs/01_SETUP_MOI_TRUONG.md) |
| Camera, đường dẫn mô hình, ngưỡng và nơi lưu dữ liệu | [Cấu hình ứng dụng](configs/config.yaml) |
| Quy trình kiểm thử tự động và thủ công | [Kế hoạch kiểm thử hệ thống](docs/SYSTEM_TEST_PLAN.md) |
| Đánh giá ba mô hình | [Kết quả nhận diện](results/tables/TV1/recognition_auc.csv), [kết quả liveness](results/tables/liveness_eval.csv), [kết quả phân loại biểu cảm](results/tables/emotion_results.csv) và [ma trận nhầm lẫn ResNet-18](results/figures/fig4_emotion_confusion.png) |
| Dữ liệu huấn luyện và ghi chú của nhóm | [Cấu trúc dữ liệu](data/README.md), [notebook](notebooks/) và [tài liệu dự án](docs/) |

Để chạy bộ kiểm thử tự động, dùng `python -m pytest` từ thư mục gốc của repo.

### Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| [`src/smartattend/`](src/smartattend/) | Ứng dụng, phát hiện và nhận diện khuôn mặt, kiểm tra liveness và phân loại biểu cảm |
| [`liveness/`](liveness/) | Công cụ chuẩn bị dữ liệu, huấn luyện và đánh giá mô hình liveness |
| [`scripts/`](scripts/) | Công cụ cài đặt, kiểm tra camera, kiểm tra mô hình và đánh giá |
| [`weights/`](weights/) | Các tệp trọng số cục bộ theo đường dẫn ứng dụng sử dụng |
| [`app_data/`](app_data/) | Dữ liệu cục bộ khi chạy, gồm cơ sở dữ liệu điểm danh |
| [`results/`](results/) | Bảng và hình đánh giá |

## Câu hỏi thường gặp và xử lý lỗi

### Vì sao lệnh kiểm tra mô hình báo `DUMMY`?

Mặc định, ứng dụng thử nạp mô hình thật. Nếu thiếu tệp trọng số hoặc không nạp được, ứng dụng sẽ cảnh báo và dùng mô hình giả lập cho mô-đun đó. Kiểm tra đường dẫn trong `configs/config.yaml`, rồi chạy lại `python scripts/check_models.py --strict`.

### Webcam không mở thì làm gì?

Đóng các ứng dụng khác đang dùng camera và kiểm tra quyền truy cập. Thử `python scripts/check_webcam.py --camera 1`. Nếu thấy đúng camera, dùng `python -m smartattend.app.main --camera 1` để chọn camera đó trong ứng dụng.

### Có cần GPU hoặc dữ liệu huấn luyện không?

Ứng dụng có thể chạy trên CPU. Để dùng mô hình thật, bạn cần các tệp trọng số đã huấn luyện. Bộ dữ liệu dùng cho việc huấn luyện và đánh giá.

### Bản ghi điểm danh được lưu ở đâu?

Mặc định, ứng dụng ghi dữ liệu vào `app_data/smartattend.db` và lưu ảnh cảnh báo trong `app_data/unknown/`. Xem thêm [dữ liệu khi chạy](app_data/README.md).

## Lưu ý khi sử dụng

- **Mục đích sử dụng:** SmartAttend là đồ án môn học, dùng để học tập và thử nghiệm trong môi trường có kiểm soát. Chỉ dùng webcam với những người đã đồng ý tham gia.
- **Thu thập dữ liệu:** Ứng dụng xử lý khung hình webcam ngay trên máy của bạn. Nhóm phát triển không tự động nhận dữ liệu người dùng từ ứng dụng.
- **Dữ liệu lưu trên máy:** Cơ sở dữ liệu SQLite mặc định tại `app_data/smartattend.db` lưu tên và mã đăng ký, vector đặc trưng khuôn mặt, bản ghi điểm danh, nhãn biểu cảm và sự kiện an ninh. Ứng dụng cũng có thể lưu ảnh cảnh báo trong `app_data/unknown/`. Báo cáo Excel xuất ra có thể chứa thông tin cá nhân.
- **Cài đặt ghi dữ liệu:** Trong [`configs/config.yaml`](configs/config.yaml), đặt `app.security_snapshot_dir` thành `""` để tắt lưu ảnh cảnh báo mới và đặt `app.emotion_log_seconds` thành `0` để tắt ghi nhãn biểu cảm định kỳ. Mỗi bản ghi điểm danh vẫn lưu một nhãn biểu cảm. Hạn chế quyền truy cập vào cơ sở dữ liệu, ảnh và báo cáo, rồi xóa các tệp khi không còn cần dùng.
- **Giới hạn của mô hình:** Kết quả nhận diện và kiểm tra có thể sai. Nhãn biểu cảm là dự đoán dựa trên ảnh khuôn mặt. Hãy kiểm tra lại bản ghi điểm danh và cảnh báo an ninh trước khi xử lý.

## Nhóm phát triển và giấy phép

| Thành viên | Vai trò |
|---|---|
| Nguyễn Thành Kiên | Trưởng nhóm, tích hợp pipeline và phát triển ứng dụng |
| Trương Nam Hùng | Phát hiện và nhận diện khuôn mặt |
| Bùi Tiến Hưng | Phân loại biểu cảm và điều phối kiểm thử |
| Nguyễn Hữu Hiếu | Phát triển và đánh giá mô hình liveness |

Mã nguồn của dự án được phát hành theo [giấy phép MIT](LICENSE).

## Ghi công

Các biểu tượng biểu cảm lấy từ bộ [Twemoji](https://github.com/twitter/twemoji#license) của Twitter, Inc. và các cộng tác viên. Phần đồ họa dùng giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Tài liệu tham khảo

- Bazarevsky và cộng sự (2019). [BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs](https://arxiv.org/abs/1907.05047). Mô hình phát hiện khuôn mặt được dùng qua MediaPipe.
- He và cộng sự (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). Kiến trúc ResNet-18 dùng cho nhận diện và phân loại biểu cảm.
- Howard và cộng sự (2019). [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244). Kiến trúc MobileNetV3-Small dùng để kiểm tra liveness.
- Goodfellow và cộng sự (2013). [Challenges in Representation Learning: A Report on Three Machine Learning Contests](https://arxiv.org/abs/1307.0414). Nguồn của bộ dữ liệu biểu cảm FER-2013.
- Zhang và cộng sự (2020). [CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations](https://arxiv.org/abs/2007.12342). Bộ dữ liệu công khai dùng trong thí nghiệm liveness.
