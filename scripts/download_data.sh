#!/usr/bin/env bash
# Download datasets with the Kaggle CLI. Run from the repo root:
#   bash scripts/download_data.sh [face|emotion|spoof|all]
# Requires kaggle.json in place (see docs/01_SETUP_MOI_TRUONG.md, section 8).
#
# !!! Fill in the dataset slugs below before running (or export them as env vars) !!!
#   - FACE_DATASET: from the COS30082 Kaggle link on Canvas ("owner/dataset-name")
#   - EMOTION_DATASET: FER-2013 image-folder version (msambare/fer2013) - double-check on Kaggle
#   - SPOOF_DATASET: anti-spoofing dataset chosen by the team (see docs/members/TV2_ANTI_SPOOFING.md)
# If a dataset belongs to a competition, use "kaggle competitions download -c <name>" instead.

set -euo pipefail

FACE_DATASET="${FACE_DATASET:-}"
EMOTION_DATASET="${EMOTION_DATASET:-msambare/fer2013}"
SPOOF_DATASET="${SPOOF_DATASET:-}"

RAW_DIR="data/raw"
TARGET="${1:-all}"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "Kaggle CLI not found. Activate the smartattend environment and try again." >&2
  exit 1
fi

download() {
  local slug="$1" dest="$2" label="$3"
  if [[ -z "$slug" ]]; then
    echo "[SKIP] $label: dataset slug not set in scripts/download_data.sh"
    return
  fi
  if [[ -n "$(ls -A "$dest" 2>/dev/null | grep -v '^.gitkeep$' || true)" ]]; then
    echo "[EXISTS] $label: $dest is not empty, skipping"
    return
  fi
  mkdir -p "$dest"
  echo "[DOWNLOAD] $label <- $slug"
  kaggle datasets download -d "$slug" -p "$dest" --unzip
  echo "[DONE] $label -> $dest"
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
  *) echo "Usage: bash scripts/download_data.sh [face|emotion|spoof|all]" >&2; exit 1 ;;
esac
