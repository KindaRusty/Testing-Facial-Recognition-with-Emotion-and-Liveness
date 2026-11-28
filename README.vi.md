# SmartAttend

[English](README.md) | **Tiếng Việt**

## Mục lục

- [Tổng quan](#tổng-quan)
- [Tính năng](#tính-năng)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
- [Sử dụng ứng dụng](#sử-dụng-ứng-dụng)
- [Cách hoạt động](#cách-hoạt-động)
- [Mô hình và kết quả](#mô-hình-và-kết-quả)
- [Bộ dữ liệu](#bộ-dữ-liệu)
- [Huấn luyện và đánh giá mô hình](#huấn-luyện-và-đánh-giá-mô-hình)
- [Kiểm thử](#kiểm-thử)
- [Tài liệu](#tài-liệu)
- [Câu hỏi thường gặp và xử lý lỗi](#câu-hỏi-thường-gặp-và-xử-lý-lỗi)
- [Hạn chế đã biết](#hạn-chế-đã-biết)
- [Lưu ý khi sử dụng](#lưu-ý-khi-sử-dụng)
- [Nhóm phát triển và giấy phép](#nhóm-phát-triển-và-giấy-phép)
- [Ghi công](#ghi-công)
- [Tài liệu tham khảo](#tài-liệu-tham-khảo)

## Tổng quan

SmartAttend là ứng dụng điểm danh trên máy tính, được xây dựng cho môn COS30082 Applied Machine Learning. Ứng dụng dùng webcam để nhận diện nhân viên đã đăng ký và kiểm tra dấu hiệu giả mạo trước khi ghi điểm danh. Giao diện PyQt5 còn hiển thị dự đoán biểu cảm, cảnh báo người lạ hoặc nghi vấn giả mạo và xuất báo cáo Excel.

Cả ba mô hình đều do nhóm tự huấn luyện hoặc fine-tune. Nhận diện khuôn mặt dùng bộ trích đặc trưng ResNet-18 huấn luyện trên bộ dữ liệu khuôn mặt Kaggle của môn học. Kiểm tra liveness dùng MobileNetV3-Small đã fine-tune, còn phân loại biểu cảm dùng ResNet-18 fine-tune trên FER-2013.

## Tính năng

| Mảng | Ứng dụng làm gì |
|---|---|
| Nhận diện khuôn mặt | So khớp từng khuôn mặt thật với nhân viên đã đăng ký bằng độ tương đồng cosine trên vector đặc trưng 512 chiều |
| Đăng ký | Mời người lạ đăng ký, chụp 8 ảnh đạt chất lượng và kiểm tra trùng người đã đăng ký |
| Kiểm tra liveness | Gắn nhãn `REAL` hoặc `SPOOF` cho từng khuôn mặt; khuôn mặt `SPOOF` không bao giờ được nhận diện hay điểm danh |
| Nhận diện biểu cảm | Hiển thị một trong bảy biểu cảm bằng biểu tượng và nhãn, làm mượt theo thời gian cho từng khuôn mặt |
| Điểm danh | Chỉ ghi điểm danh sau 8 khung hình `REAL` liên tiếp, 5 trên 8 lượt bỏ phiếu cùng danh tính và thời gian chờ 30 phút |
| Cảnh báo an ninh | Phát cảnh báo kèm ảnh khi người lạ đứng quá 3 giây hoặc có hành vi giả mạo quá 1,5 giây |
| Lịch sử và báo cáo | Liệt kê điểm danh và sự kiện an ninh theo ngày, xuất báo cáo Excel gồm đi muộn và vắng mặt |
| Dashboard | Vẽ xu hướng biểu cảm của nhân viên đã đăng ký |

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

Các tệp trọng số quá lớn để đưa vào git. Tải chúng từ [thư mục trọng số SmartAttend trên Google Drive](https://drive.google.com/drive/folders/1ZRFYjl9_k5YEGNKOEMyds2jYhN2J3kz7?usp=sharing). Đặt từng tệp vào đường dẫn dưới đây, cũng là đường dẫn khai báo trong [`configs/config.yaml`](configs/config.yaml).

| Mô hình | Đường dẫn |
|---|---|
| Nhận diện khuôn mặt | `weights/recognition/triplet_v4_mask_best.pth` |
| Kiểm tra liveness | `weights/liveness/mobilenetv3_v2.pth` |
| Phân loại biểu cảm | `weights/emotion/resnet18_best.pth` |

Repo cũng có sẵn [tệp trọng số liveness](liveness/mobilenetv3_v2.pth) để bạn chép vào đường dẫn tương ứng. Xem [hướng dẫn về trọng số](weights/README.md) để biết quy tắc đặt tên và nhật ký huấn luyện của từng tệp.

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

## Sử dụng ứng dụng

### Màn hình trực tiếp

Mỗi khuôn mặt được đóng khung màu. Xanh lá là nhân viên đã đăng ký, vàng là người thật chưa đăng ký, đỏ là `SPOOF`. Bảng bên phải hiển thị tên, mã nhân viên, nhãn liveness và biểu tượng biểu cảm của người đứng trước camera.

### Đăng ký nhân viên mới

Khi một khuôn mặt thật chưa đăng ký đứng trước camera một lúc, ứng dụng hiện thông báo mời đăng ký. Bấm **Register**, nhập họ tên và mã nhân viên, rồi bấm **Start auto capture**. Ứng dụng đếm ngược ngắn để người đăng ký vào đúng vị trí trước khi chụp.

Ứng dụng chỉ giữ ảnh khi khuôn mặt là người thật, đủ nét và nhìn thẳng vào camera. Hai ảnh cách nhau khoảng 2 giây, nên các lần xoay đầu nhẹ cho mẫu đa dạng hơn. Sau 8 ảnh, ứng dụng hiển thị ảnh thu nhỏ và kiểm tra khuôn mặt có trùng ai đã đăng ký không. Dữ liệu đăng ký được lưu vào cơ sở dữ liệu và nạp lại khi mở ứng dụng.

### Điểm danh

Một khung hình chưa đủ để ghi điểm danh. Cùng một khuôn mặt đang được theo dõi phải `REAL` trong 8 khung hình liên tiếp và khớp cùng một nhân viên ở ít nhất 5 trong 8 khung hình gần nhất. Một nhân viên không được điểm danh lại trong vòng 30 phút, kể cả khi mở lại ứng dụng.

### Settings

**Settings** cho phép đổi ngưỡng nhận diện trong lúc video vẫn chạy. Tăng ngưỡng nếu người lạ được đóng khung xanh, giảm ngưỡng nếu người đã đăng ký thường bị báo là người lạ. **Save to config.yaml** lưu giá trị mới cho lần mở sau. Ngưỡng mặc định là 0,50.

### Lịch sử, báo cáo và cảnh báo

**History** liệt kê điểm danh và sự kiện an ninh theo khoảng ngày, kèm ảnh lưu lại cho mỗi cảnh báo. **Export report** xuất tệp Excel gồm ba trang: lần điểm danh đầu tiên mỗi ngày kèm cờ đi muộn, ngày vắng mặt trong tuần làm việc, và sự kiện an ninh. Giờ bắt đầu làm việc dùng để tính đi muộn là `app.work_start_time` trong tệp cấu hình.

## Cách hoạt động

![Sơ đồ SmartAttend từ webcam qua phát hiện, theo dõi, kiểm tra liveness, nhận diện và dự đoán biểu cảm đến lưu điểm danh, xem lịch sử, bảng thống kê và xuất Excel](docs/assets/smartattend-workflow.svg)

MediaPipe phát hiện từng khuôn mặt, xoay cho hai mắt nằm ngang và cắt ảnh RGB 112 × 112 với lề 60%. Mô hình liveness chạy trước, và xác suất người thật được lấy trung bình trên 10 khung hình gần nhất của cùng khuôn mặt. Ứng dụng bỏ qua nhận diện và dự đoán biểu cảm khi khuôn mặt bị phân loại là `SPOOF`.

Với khuôn mặt thật, mô hình nhận diện tạo vector đặc trưng đã chuẩn hóa L2. Điểm của mỗi nhân viên là trung bình hai mẫu đăng ký giống nhất. Kết quả chỉ được chấp nhận khi điểm đạt ít nhất 0,50 và hơn người đứng thứ hai ít nhất 0,05. Mô hình biểu cảm chạy mỗi ba khung hình và trộn đều dự đoán mới với dự đoán trước đó.

Bộ theo dõi dựa trên IoU nối các khuôn mặt qua các khung hình, nên mỗi người giữ riêng lịch sử liveness, phiếu bầu danh tính và bộ đếm cảnh báo. Người lạ và các trường hợp nghi ngờ giả mạo đều có thể kích hoạt cảnh báo.

## Mô hình và kết quả

Mọi số liệu bên dưới lấy từ các tệp trong [`results/tables/`](results/tables/). Báo cáo nhóm giải thích cách huấn luyện từng mô hình và lý do chọn mô hình triển khai.

### Nhận diện khuôn mặt

Đánh giá dùng 8.805 cặp có nhãn trong `verification_pairs_val.txt`. Các lần huấn luyện được chọn epoch trên bộ cặp phát triển riêng, tạo từ `val_data`. EER là tỉ lệ lỗi cân bằng.

| Mô hình | AUC (cosine) | EER | TPR tại FPR = 1% | AUC (Euclid trên vector chưa chuẩn hóa) |
|---|---|---|---|---|
| Softmax (phân loại) | 0,951 | 0,108 | 0,583 | 0,735 |
| Triplet v4 (học metric batch-hard) | 0,965 | 0,091 | 0,589 | 0,899 |
| ArcFace | 0,934 | 0,139 | 0,574 | 0,678 |
| Triplet v4 + fine-tune khẩu trang (triển khai) | 0,963 | 0,096 | 0,600 | 0,881 |

Với vector đã chuẩn hóa L2, bình phương khoảng cách Euclid bằng 2 − 2 × độ tương đồng cosine, nên hai thước đo cho cùng AUC. Khoảng cách Euclid trên vector chưa chuẩn hóa kém hơn rõ rệt, đó là lý do ứng dụng chuẩn hóa mọi vector. Nguồn: [`recognition_auc.csv`](results/tables/TV1/recognition_auc.csv) và [`recognition_auc_all_runs.csv`](results/tables/TV1/recognition_auc_all_runs.csv).

### Kiểm tra liveness

Mô hình triển khai được huấn luyện trên một phần CelebA-Spoof và video của ba thành viên. Video của thành viên thứ tư (NTK) dùng để chọn checkpoint và đánh giá. "Bỏ viền" chỉ giữ 60% phần giữa của ảnh cắt, để kiểm tra mô hình có học khung điện thoại thay vì khuôn mặt hay không.

| Mô hình | NTK APCER | NTK BPCER | NTK ACER | NTK ACER, bỏ viền | CelebA-Spoof ACER | CelebA-Spoof AUC |
|---|---|---|---|---|---|---|
| MobileNetV3-Small v2 (triển khai) | 0,024 | 0,000 | 0,012 | 0,010 | 0,162 | 0,943 |

Nguồn: [`liveness_eval.csv`](results/tables/liveness_eval.csv). Tệp này cũng có kết quả của hai checkpoint trước để so sánh.

### Nhận diện biểu cảm

| Mô hình | Số tham số | Accuracy | Macro-F1 | Recall lớp disgust | ms mỗi khuôn mặt trên CPU |
|---|---|---|---|---|---|
| mini-Xception | 57 nghìn | 59,91% | 0,563 | 72,1% | 2,7 |
| ResNet-18 (triển khai) | 11,2 triệu | 66,69% | 0,636 | 70,3% | 14,4 |

Cả hai mô hình được đánh giá trên 7.178 ảnh test của FER-2013. Nguồn: [`emotion_results.csv`](results/tables/emotion_results.csv) và [ma trận nhầm lẫn ResNet-18](results/figures/fig4_emotion_confusion.png).

### Tốc độ

Trên CPU laptop Intel Core i5-12450HX, toàn bộ pipeline mất 29,9 ms mỗi khung hình (33 FPS) với một khuôn mặt. Với hai khuôn mặt, thời gian là 73,7 ms mỗi khung hình (14 FPS). Các số này chưa tính thời gian đọc camera và vẽ giao diện. Nguồn: [`system_performance.csv`](results/tables/system_performance.csv).

## Bộ dữ liệu

Bộ dữ liệu không nằm trong git vì dung lượng lớn và chứa khuôn mặt thật. Chạy `python scripts/setup_folders.py` để tạo thư mục, rồi đặt từng bộ dữ liệu theo [cấu trúc dữ liệu](data/README.md).

| Bộ dữ liệu | Dùng cho | Thư mục |
|---|---|---|
| Bộ khuôn mặt Kaggle của môn học (4.000 danh tính) | Huấn luyện và đánh giá nhận diện | `data/raw/face_kaggle/` |
| Một phần CelebA-Spoof | Huấn luyện và đánh giá liveness | `data/processed/spoof_celeba/` |
| Video webcam của nhóm (mặt thật và phát lại trên điện thoại) | Huấn luyện và đánh giá liveness | `data/raw/spoof_selfcollected/` |
| FER-2013 (bảy biểu cảm) | Huấn luyện và đánh giá nhận diện biểu cảm | `data/raw/emotion_fer2013/` |

Video của nhóm có khuôn mặt các thành viên, nên không được chia sẻ công khai.

## Huấn luyện và đánh giá mô hình

Phần này chỉ cần khi muốn tái tạo kết quả. Bản thân ứng dụng chỉ cần các tệp trọng số. Việc huấn luyện chạy trên GPU của Google Colab hoặc Kaggle, và các lệnh dưới đây khớp với những lần chạy tạo ra mô hình triển khai.

### Nhận diện khuôn mặt

Mô hình softmax khởi tạo từ trọng số ImageNet. Mô hình triplet và ArcFace khởi tạo từ checkpoint softmax, còn mô hình triển khai fine-tune Triplet v4 với khẩu trang giả lập.

```bash
# Mô hình cơ sở softmax (phân loại)
python -m smartattend.recognition.train --loss softmax --run-name softmax --epochs 25 \
    --batch-size 256 --input-size 64 --remove-maxpool

# Tạo cặp phát triển từ val_data để chọn epoch tốt nhất
python scripts/make_dev_pairs.py

# Triplet loss batch-hard (Triplet v4)
python -m smartattend.recognition.train --loss triplet --run-name triplet_v4 --epochs 10 \
    --p 32 --k 4 --lr 5e-5 --margin 0.2 --weight-decay 0 --input-size 64 --remove-maxpool \
    --no-pretrained --init-weights weights/recognition/softmax_best.pth \
    --dev-pairs data/processed/dev_pairs_val.txt

# ArcFace (scale 30, margin 0.5, tăng dần margin trong 3 epoch đầu)
python -m smartattend.recognition.train --loss arcface --run-name arcface_v1 --epochs 15 \
    --batch-size 256 --lr 0.02 --label-smoothing 0 --arc-scale 30 --arc-margin 0.5 \
    --arc-warmup-epochs 3 --input-size 64 --remove-maxpool --no-pretrained \
    --init-weights weights/recognition/softmax_best.pth --dev-pairs data/processed/dev_pairs_val.txt

# Mô hình triển khai: fine-tune Triplet v4 với khẩu trang giả lập
python -m smartattend.recognition.train --loss triplet --run-name triplet_v4_mask --epochs 5 \
    --p 32 --k 4 --lr 2e-5 --margin 0.2 --weight-decay 0 --mask-prob 0.5 --input-size 64 \
    --remove-maxpool --no-pretrained --init-weights weights/recognition/triplet_v4_best.pth \
    --dev-pairs data/processed/dev_pairs_val.txt

# ROC, AUC, EER và TPR tại FPR = 1% trên các cặp có nhãn
python -m smartattend.recognition.evaluate --weights weights/recognition/triplet_v4_mask_best.pth \
    --at-threshold 0.335 0.50
```

### Kiểm tra liveness

```bash
# Cắt khuôn mặt từ video của nhóm (mỗi khung hình thứ năm)
python liveness/extract_frames.py --raw data/raw --out data/processed/spoof --every 5

# Mô hình v2: 16.000 ảnh mỗi epoch, 60% CelebA-Spoof và 40% dữ liệu của nhóm
python -m liveness.train \
    --train-dirs data/processed/spoof_celeba/train data/processed/spoof_split/train \
    --train-share 0.6 0.4 --epoch-size 16000 \
    --val-dirs data/processed/spoof_celeba/val data/processed/spoof_split/val \
    --epochs 12 --note "v2 celeba+self, crop aug"

# APCER, BPCER, ACER và AUC theo từng người, có và không có viền điện thoại
python -m liveness.evaluate weights/liveness/mobilenetv3_v2.pth --held-out NTK
```

### Nhận diện biểu cảm

```bash
python -m smartattend.emotion.train --model mini_xception
python -m smartattend.emotion.train --model resnet18
python -m smartattend.emotion.evaluate --model resnet18 --weights weights/emotion/resnet18_best.pth
```

Mặc định, mini-Xception huấn luyện 60 epoch và ResNet-18 huấn luyện 30 epoch. Các notebook trong [`notebooks/`](notebooks/) chứa toàn bộ quá trình huấn luyện kèm kết quả.

## Kiểm thử

Chạy bộ kiểm thử đơn vị và giao diện từ thư mục gốc của repo.

```bash
python -m pytest
```

Các bước kiểm tra còn lại cần trọng số thật, riêng phép đo tốc độ cần webcam hoặc tệp video.

```bash
python scripts/run_system_test_automated.py            # các ca kiểm thử hệ thống tự động TC01 đến TC10
python scripts/benchmark_pipeline.py --frames 600     # đo thời gian từng bước trên webcam
python scripts/check_report_numbers.py                # so số liệu trong báo cáo với tệp kết quả
```

Các ca kiểm thử thủ công, như giơ ảnh in hoặc điện thoại trước webcam, được mô tả trong [kế hoạch kiểm thử hệ thống](docs/SYSTEM_TEST_PLAN.md).

## Tài liệu

| Chủ đề | Tài liệu |
|---|---|
| Cài đặt trên Windows, macOS hoặc Linux | [Hướng dẫn cài môi trường](docs/01_SETUP_MOI_TRUONG.md) |
| Camera, đường dẫn mô hình, ngưỡng và nơi lưu dữ liệu | [Cấu hình ứng dụng](configs/config.yaml) |
| Quy trình kiểm thử tự động và thủ công | [Kế hoạch kiểm thử hệ thống](docs/SYSTEM_TEST_PLAN.md) |
| Đánh giá ba mô hình | [Kết quả nhận diện](results/tables/TV1/recognition_auc.csv), [kết quả liveness](results/tables/liveness_eval.csv), [kết quả phân loại biểu cảm](results/tables/emotion_results.csv) và [ma trận nhầm lẫn ResNet-18](results/figures/fig4_emotion_confusion.png) |
| Dữ liệu huấn luyện và ghi chú của nhóm | [Cấu trúc dữ liệu](data/README.md), [notebook](notebooks/) và [tài liệu dự án](docs/) |

### Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| [`src/smartattend/`](src/smartattend/) | Ứng dụng, phát hiện và nhận diện khuôn mặt, kiểm tra liveness và phân loại biểu cảm |
| [`liveness/`](liveness/) | Công cụ chuẩn bị dữ liệu, huấn luyện và đánh giá mô hình liveness |
| [`scripts/`](scripts/) | Công cụ cài đặt, kiểm tra camera, kiểm tra mô hình và đánh giá |
| [`notebooks/`](notebooks/) | Quá trình huấn luyện mô hình nhận diện và biểu cảm, kèm kết quả |
| [`configs/`](configs/) | Tệp cấu hình chung mà mọi mô-đun đều đọc |
| [`tests/`](tests/) | Kiểm thử đơn vị và giao diện |
| [`weights/`](weights/) | Các tệp trọng số cục bộ theo đường dẫn ứng dụng sử dụng |
| [`app_data/`](app_data/) | Dữ liệu cục bộ khi chạy, gồm cơ sở dữ liệu điểm danh |
| [`results/`](results/) | Bảng và hình đánh giá |

## Câu hỏi thường gặp và xử lý lỗi

### Vì sao lệnh kiểm tra mô hình báo `DUMMY`?

Mặc định, ứng dụng thử nạp mô hình thật. Nếu thiếu tệp trọng số hoặc không nạp được, ứng dụng sẽ cảnh báo và dùng mô hình giả lập cho mô-đun đó. Kiểm tra đường dẫn trong `configs/config.yaml`, rồi chạy lại `python scripts/check_models.py --strict`.

### Webcam không mở thì làm gì?

Đóng các ứng dụng khác đang dùng camera và kiểm tra quyền truy cập. Thử `python scripts/check_webcam.py --camera 1`. Nếu thấy đúng camera, dùng `python -m smartattend.app.main --camera 1` để chọn camera đó trong ứng dụng.

### Vì sao người đã đăng ký bị báo là người lạ, hoặc người lạ bị nhận nhầm?

Ngưỡng nhận diện là sự đánh đổi giữa bỏ sót người đúng và nhận nhầm người sai. Mở **Settings**, chỉnh ngưỡng trong lúc quan sát khung màu, rồi lưu lại. Đăng ký lại trong điều kiện ánh sáng thường dùng cũng giúp ích, vì ứng dụng so khuôn mặt với ảnh lúc đăng ký.

### Vì sao đăng ký dừng trước khi đủ 8 ảnh?

Ứng dụng chỉ nhận ảnh nét, là người thật và nhìn thẳng camera, và dừng sau 30 giây. Hãy tăng ánh sáng, nhìn thẳng vào camera và giữ yên giữa các lần chụp, rồi thử lại.

### Có cần GPU hoặc dữ liệu huấn luyện không?

Ứng dụng có thể chạy trên CPU. Để dùng mô hình thật, bạn cần các tệp trọng số đã huấn luyện. Bộ dữ liệu dùng cho việc huấn luyện và đánh giá.

### Bản ghi điểm danh được lưu ở đâu?

Mặc định, ứng dụng ghi dữ liệu vào `app_data/smartattend.db` và lưu ảnh cảnh báo trong `app_data/unknown/`. Xem thêm [dữ liệu khi chạy](app_data/README.md).

## Hạn chế đã biết

- Liveness mới được kiểm tra trên một số ít video webcam trong một căn phòng. Một số ảnh trên màn hình điện thoại vẫn được nhận là `REAL` khi đổi ánh sáng và góc quay.
- Ngưỡng nhận diện 0,50 giảm nhận nhầm nhưng từ chối nhiều cặp đúng hơn so với điểm vận hành FPR 1% (0,335).
- Nhãn biểu cảm mô tả cử động khuôn mặt, không phải cảm xúc thật của một người. Các lớp như fear và sad của FER-2013 thường bị nhầm với nhau.
- Khả năng nhận diện khi đeo khẩu trang được huấn luyện bằng khẩu trang giả lập và chưa được đo trên khẩu trang thật.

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

- Arriaga và cộng sự (2017). [Real-time Convolutional Neural Networks for Emotion and Gender Classification](https://arxiv.org/abs/1710.07557). Mô hình biểu cảm mini-Xception.
- Bazarevsky và cộng sự (2019). [BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs](https://arxiv.org/abs/1907.05047). Mô hình phát hiện khuôn mặt được dùng qua MediaPipe.
- Deng và cộng sự (2019). [ArcFace: Additive Angular Margin Loss for Deep Face Recognition](https://arxiv.org/abs/1801.07698). Hàm mất mát ArcFace.
- Goodfellow và cộng sự (2013). [Challenges in Representation Learning: A Report on Three Machine Learning Contests](https://arxiv.org/abs/1307.0414). Nguồn của bộ dữ liệu biểu cảm FER-2013.
- He và cộng sự (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). Kiến trúc ResNet-18 dùng cho nhận diện và phân loại biểu cảm.
- Hermans và cộng sự (2017). [In Defense of the Triplet Loss for Person Re-Identification](https://arxiv.org/abs/1703.07737). Cách chọn mẫu khó batch-hard cho triplet loss.
- Howard và cộng sự (2019). [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244). Kiến trúc MobileNetV3-Small dùng để kiểm tra liveness.
- Schroff và cộng sự (2015). [FaceNet: A Unified Embedding for Face Recognition and Clustering](https://arxiv.org/abs/1503.03832). Triplet loss cho vector đặc trưng khuôn mặt.
- Zhang và cộng sự (2020). [CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations](https://arxiv.org/abs/2007.12342). Bộ dữ liệu công khai dùng trong thí nghiệm liveness.
- ISO/IEC 30107-3:2017. Biometric presentation attack detection, Part 3: Testing and reporting. Định nghĩa APCER, BPCER và ACER.
