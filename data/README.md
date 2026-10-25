# data/ — KHÔNG commit dữ liệu lên git

Thư mục này bị `.gitignore` chặn, trừ file README này. Lý do: dataset rất nặng, và có ảnh khuôn mặt của người thật (quyền riêng tư).

Tạo cấu trúc thư mục bằng lệnh `python scripts/setup_folders.py`.

```
data/
├── raw/                          # dữ liệu gốc, chỉ đọc, không chỉnh sửa
│   ├── face_kaggle/              # TV1: classification_data/, verification_data/, verification_pairs_val.txt
│   ├── spoof_public/             # TV2: dataset anti-spoofing công khai
│   ├── spoof_selfcollected/      # TV2: video tự quay, đặt tên theo quy ước trong docs/members/TV2_ANTI_SPOOFING.md
│   └── emotion_fer2013/          # TV3: train/<cảm xúc>/*.jpg, test/<cảm xúc>/*.jpg
└── processed/                    # dữ liệu sinh ra bằng script (crop, căn chỉnh, tách frame); xoá đi tạo lại được
```

**Nguồn bản gốc dùng chung:** thư mục Google Drive của nhóm `SmartAttend/data/`. Mỗi người tải về đúng vị trí ở trên.
