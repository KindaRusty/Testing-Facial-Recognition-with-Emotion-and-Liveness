#!/usr/bin/env bash
# Download datasets with the Kaggle CLI. Run from the repo root:
#   bash scripts/download_data.sh [face|emotion|spoof|all]
# Requires kaggle.json in place (see docs/01_SETUP_MOI_TRUONG.md, section 8).
#
# Sources (override any of them with an env var of the same name):
#   - FACE_COMPETITION: the course dataset is a Kaggle COMPETITION, not a regular dataset.
#     Before the first download, open the competition page while logged in and accept its rules
#     (https://www.kaggle.com/competitions/11-785-fall-20-homework-2-part-2/rules), otherwise Kaggle returns 403.
#   - EMOTION_DATASET: FER-2013 image-folder version (msambare/fer2013) - double-check on Kaggle
#   - SPOOF_DATASET: anti-spoofing dataset chosen by the team (see docs/members/TV2_ANTI_SPOOFING.md)

set -euo pipefail

FACE_COMPETITION="${FACE_COMPETITION:-11-785-fall-20-homework-2-part-2}"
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

download_competition() {
  local name="$1" dest="$2" label="$3"
  if [[ -n "$(ls -A "$dest" 2>/dev/null | grep -v '^.gitkeep$' || true)" ]]; then
    echo "[EXISTS] $label: $dest is not empty, skipping"
    return
  fi
  mkdir -p "$dest"
  echo "[DOWNLOAD] $label <- competition $name"
  kaggle competitions download -c "$name" -p "$dest"
  # The competitions command has no --unzip flag; Python's zipfile works on every OS (incl. Git Bash).
  for zip in "$dest"/*.zip; do
    [[ -e "$zip" ]] || continue
    python -m zipfile -e "$zip" "$dest" && rm "$zip"
  done
  echo "[DONE] $label -> $dest  (next: python scripts/inspect_face_dataset.py)"
}

case "$TARGET" in
  face)    download_competition "$FACE_COMPETITION" "$RAW_DIR/face_kaggle" "Face recognition" ;;
  emotion) download "$EMOTION_DATASET" "$RAW_DIR/emotion_fer2013" "Emotion (FER-2013)" ;;
  spoof)   download "$SPOOF_DATASET"   "$RAW_DIR/spoof_public"    "Anti-spoofing" ;;
  all)
    download_competition "$FACE_COMPETITION" "$RAW_DIR/face_kaggle" "Face recognition"
    download "$EMOTION_DATASET" "$RAW_DIR/emotion_fer2013" "Emotion (FER-2013)"
    download "$SPOOF_DATASET"   "$RAW_DIR/spoof_public"    "Anti-spoofing"
    ;;
  *) echo "Usage: bash scripts/download_data.sh [face|emotion|spoof|all]" >&2; exit 1 ;;
esac
