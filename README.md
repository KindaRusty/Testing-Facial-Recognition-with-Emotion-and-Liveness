# SmartAttend: Facial Recognition with Emotion & Liveness

**COS30082 Applied Machine Learning**: hệ thống điểm danh doanh nghiệp bằng khuôn mặt, chạy realtime qua webcam, gồm:

- **Face verification** bằng CNN embedding (Softmax, Triplet, ArcFace), đánh giá bằng ROC/AUC
- **Anti-spoofing** (liveness): chặn ảnh in và ảnh trên màn hình
- **Emotion detection**: 7 cảm xúc, hiển thị bằng icon kèm nhãn
- **GUI PyQt5**: nhận diện, đăng ký nhân viên mới, ghi điểm danh

Mọi model đều do nhóm tự train hoặc fine-tune. Không dùng model pre-trained nguyên vẹn.

## Bắt đầu từ đâu?

| Bước | Tài liệu |
|---|---|
| 1. Hiểu dự án | [`docs/00_TONG_QUAN_DU_AN.md`](docs/00_TONG_QUAN_DU_AN.md) |
| 2. Setup môi trường (**hạn T3 27/10**) | [`docs/01_SETUP_MOI_TRUONG.md`](docs/01_SETUP_MOI_TRUONG.md) |
| 3. Xem lịch 4 tuần | [`docs/02_TIMELINE_4_TUAN.md`](docs/02_TIMELINE_4_TUAN.md) |
| 4. Quy ước Git và interface | [`docs/03_QUY_UOC_VA_INTERFACE.md`](docs/03_QUY_UOC_VA_INTERFACE.md) |
| 5. Việc của bạn | [`docs/members/`](docs/members/) (TV1–TV4) |
| 6. Report, video, nộp bài, phỏng vấn | [`docs/04_REPORT_VIDEO_NOP_BAI.md`](docs/04_REPORT_VIDEO_NOP_BAI.md) |

## Cài đặt nhanh

```bash
conda env create -f environment.yml && conda activate smartattend
# Cài PyTorch theo loại máy TRƯỚC (xem docs/01_SETUP_MOI_TRUONG.md, Bước 5), ví dụ máy không có GPU:
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .

python scripts/setup_folders.py
python scripts/check_env.py
pytest
python scripts/check_webcam.py
```

## Cấu trúc

```
configs/config.yaml     cấu hình chung (đường dẫn, ngưỡng, siêu tham số runtime)
src/smartattend/
  common/               interface giữa các module, metric, config, model giả
  recognition/          TV1: face verification
  liveness/             TV2: anti-spoofing
  emotion/              TV3: emotion detection
  app/                  TV4: detector, GUI, database
scripts/                kiểm tra môi trường, webcam, tải dataset
data/ weights/ app_data/   không commit (xem README trong từng thư mục)
results/                hình và bảng dùng cho report
docs/                   kế hoạch dự án
```

## Chạy ứng dụng

```bash
python -m smartattend.app.main     # (TV4 sẽ hoàn thiện ở tuần 1-2)
```

## Ghi nguồn

- Icon cảm xúc: [Twemoji](https://github.com/twitter/twemoji), giấy phép CC-BY 4.0 (thêm khi TV3 đưa icon vào repo)
