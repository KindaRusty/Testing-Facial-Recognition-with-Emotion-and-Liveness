"""Create the folders that git does not track (data, weights, app_data).

Usage:  python scripts/setup_folders.py
Run once right after cloning. Safe to run again.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FOLDERS = [
    "data/raw/face_kaggle",          # Member 1 - course Kaggle dataset
    "data/raw/spoof_public",         # Member 2 - public anti-spoofing dataset
    "data/raw/spoof_selfcollected",  # Member 2 - self-recorded videos
    "data/raw/emotion_fer2013",      # Member 3 - FER-2013
    "data/processed",                # cropped/aligned faces generated from data/raw
    "weights/recognition",           # Member 1
    "weights/liveness",              # Member 2
    "weights/emotion",               # Member 3
    "app_data/unknown",              # Member 4 - unknown-face snapshots (innovation)
    "results/figures",
    "results/tables",
]

if __name__ == "__main__":
    for rel in FOLDERS:
        (REPO_ROOT / rel).mkdir(parents=True, exist_ok=True)
        print(f"[ OK ] {rel}")
