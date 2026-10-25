#!/usr/bin/env bash
# Tải dataset bằng Kaggle CLI. Chạy từ thư mục gốc repo:  bash scripts/download_data.sh [face|emotion|spoof|all]
# Yêu cầu: đã đặt kaggle.json (xem docs/01_SETUP_MOI_TRUONG.md, Bước 7).
#
# !!! Điền slug dataset vào 3 biến dưới đây trước khi chạy !!!
#   - FACE_DATASET: lấy từ link Kaggle trên Canvas của môn COS30082 (dạng "owner/dataset-name")
#   - EMOTION_DATASET: FER-2013 bản thư mục ảnh (msambare/fer2013) - kiểm tra lại trên Kaggle
#   - SPOOF_DATASET: dataset anti-spoofing nhóm đã chọn (xem docs/members/TV2_ANTI_SPOOFING.md)
# Nếu dataset là của một competition, dùng "kaggle competitions download -c <tên>" thay vì "datasets".

set -euo pipefail

FACE_DATASET="${FACE_DATASET:-}"
EMOTION_DATASET="${EMOTION_DATASET:-msambare/fer2013}"
SPOOF_DATASET="${SPOOF_DATASET:-}"

RAW_DIR="data/raw"
TARGET="${1:-all}"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "Chưa có Kaggle CLI. Kích hoạt môi trường smartattend rồi chạy lại." >&2
  exit 1
fi

download() {
  local slug="$1" dest="$2" label="$3"
  if [[ -z "$slug" ]]; then
    echo "[BỎ QUA] $label: chưa điền slug dataset trong scripts/download_data.sh"
    return
  fi
  if [[ -n "$(ls -A "$dest" 2>/dev/null | grep -v '^.gitkeep$' || true)" ]]; then
    echo "[ĐÃ CÓ] $label: $dest không trống, bỏ qua"
    return
  fi
  mkdir -p "$dest"
  echo "[TẢI] $label <- $slug"
  kaggle datasets download -d "$slug" -p "$dest" --unzip
  echo "[XONG] $label -> $dest"
}

case "$TARGET" in
  face)    download "$FACE_DATASET"    "$RAW_DIR/face_kaggle"     "Face recognition" ;;
  emotion) download "$EMOTION_DATASET" "$RAW_DIR/emotion_fer2013" "Emotion (FER-2013)" ;;
  spoof)   download "$SPOOF_DATASET"   "$RAW_DIR/spoof_public"    "Anti-spoofing" ;;
  all)
    download "$FACE_DATASET"    "$RAW_DIR/face_kaggle"     "Face recognition"
    download "$EMOTION_DATASET" "$RAW_DIR/emotion_fer2013" "Emotion (FER-2013)"
    download "$SPOOF_DATASET"   "$RAW_DIR/spoof_public"    "Anti-spoofing"
    ;;
  *) echo "Dùng: bash scripts/download_data.sh [face|emotion|spoof|all]" >&2; exit 1 ;;
esac
