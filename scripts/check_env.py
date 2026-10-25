"""Kiểm tra môi trường của từng thành viên. Chạy:  python scripts/check_env.py

Mỗi người chạy và gửi ảnh chụp kết quả vào nhóm chat trước hết thứ Ba 27/10.
"""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"
problems = 0


def report(status: str, msg: str) -> None:
    global problems
    if status == FAIL:
        problems += 1
    print(f"{status} {msg}")


def check_python() -> None:
    v = sys.version_info
    if (v.major, v.minor) == (3, 11):
        report(OK, f"Python {platform.python_version()}")
    elif (3, 10) <= (v.major, v.minor) <= (3, 12):
        report(WARN, f"Python {platform.python_version()} - chạy được, nhưng nhóm thống nhất 3.11")
    else:
        report(FAIL, f"Python {platform.python_version()} - cần 3.10-3.12 (mediapipe chưa hỗ trợ bản khác)")


def check_packages() -> None:
    packages = {
        "numpy": "numpy", "cv2": "opencv-contrib-python", "mediapipe": "mediapipe",
        "PyQt5": "PyQt5", "torch": "torch", "torchvision": "torchvision", "timm": "timm",
        "sklearn": "scikit-learn", "pandas": "pandas", "matplotlib": "matplotlib",
        "yaml": "pyyaml", "openpyxl": "openpyxl", "smartattend": "smartattend (pip install -e .)",
    }
    for module, pip_name in packages.items():
        try:
            mod = importlib.import_module(module)
            report(OK, f"{pip_name} {getattr(mod, '__version__', '')}")
        except Exception as e:  # noqa: BLE001 - any import failure is a setup problem
            report(FAIL, f"{pip_name} - không import được ({e.__class__.__name__}: {e})")

    try:
        import numpy
        if int(numpy.__version__.split(".")[0]) >= 2:
            report(FAIL, "numpy >= 2 sẽ làm hỏng mediapipe -> pip install numpy==1.26.4")
    except ImportError:
        pass


def check_torch_device() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        report(OK, f"GPU CUDA: {torch.cuda.get_device_name(0)}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        report(OK, "GPU Apple MPS (Mac M-series)")
    else:
        report(WARN, "Không có GPU - chạy app được, nhưng TRAIN nên dùng Colab/Kaggle")


def check_folders() -> None:
    required = [
        "configs/config.yaml", "data/raw", "data/processed", "weights", "results/figures",
        "results/tables", "app_data", "src/smartattend/common/interfaces.py",
    ]
    for rel in required:
        path = REPO_ROOT / rel
        report(OK if path.exists() else FAIL, f"{rel}")


def check_datasets() -> None:
    raw = REPO_ROOT / "data" / "raw"
    for name in ("face_kaggle", "spoof_public", "spoof_selfcollected", "emotion_fer2013"):
        folder = raw / name
        has_data = folder.exists() and any(p.name != ".gitkeep" for p in folder.iterdir())
        report(OK if has_data else WARN, f"data/raw/{name} {'có dữ liệu' if has_data else 'đang trống'}")


if __name__ == "__main__":
    print(f"=== SmartAttend environment check - {platform.system()} {platform.machine()} ===")
    check_python()
    check_packages()
    check_torch_device()
    check_folders()
    check_datasets()
    print("=" * 60)
    print("TẤT CẢ ĐỀU ỔN" if problems == 0 else f"CÓ {problems} LỖI CẦN SỬA - xem docs/01_SETUP_MOI_TRUONG.md mục 10")
    sys.exit(1 if problems else 0)
