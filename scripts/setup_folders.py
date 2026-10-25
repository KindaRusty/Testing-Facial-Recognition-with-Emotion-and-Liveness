"""Tạo các thư mục không được git theo dõi (data, weights, app_data). Chạy:  python scripts/setup_folders.py

Chạy một lần ngay sau khi clone repo. Chạy lại nhiều lần cũng không sao.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FOLDERS = [
    "data/raw/face_kaggle",          # TV1 - dataset Kaggle của môn học
    "data/raw/spoof_public",         # TV2 - dataset anti-spoofing công khai
    "data/raw/spoof_selfcollected",  # TV2 - video nhóm tự quay
    "data/raw/emotion_fer2013",      # TV3 - FER-2013
    "data/processed",                # ảnh đã crop/căn chỉnh, sinh ra từ data/raw
    "weights/recognition",           # TV1
    "weights/liveness",              # TV2
    "weights/emotion",               # TV3
    "app_data/unknown",              # TV4 - ảnh chụp người lạ (innovation)
    "results/figures",
    "results/tables",
]

if __name__ == "__main__":
    for rel in FOLDERS:
        (REPO_ROOT / rel).mkdir(parents=True, exist_ok=True)
        print(f"[ OK ] {rel}")
