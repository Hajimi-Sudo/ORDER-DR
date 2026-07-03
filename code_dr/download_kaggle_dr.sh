#!/usr/bin/env bash
set -euo pipefail

export PATH="/root/miniconda3/bin:$PATH"

ROOT="${1:-data/dr}"
mkdir -p "$ROOT"

if [ -f "$HOME/.kaggle/kaggle.json" ]; then
  chmod 600 "$HOME/.kaggle/kaggle.json"
elif [ -n "${KAGGLE_USERNAME:-}" ] && [ -n "${KAGGLE_KEY:-}" ]; then
  echo "Using Kaggle credentials from KAGGLE_USERNAME/KAGGLE_KEY."
else
  echo "Missing Kaggle credentials."
  echo "Create a Kaggle API token and place kaggle.json under ~/.kaggle/, or export KAGGLE_USERNAME and KAGGLE_KEY."
  exit 2
fi

python -m pip install -q kaggle

mkdir -p "$ROOT/aptos2019"
for attempt in 1 2 3 4 5; do
  echo "APTOS download attempt ${attempt}/5"
  if kaggle competitions download -c aptos2019-blindness-detection -p "$ROOT/aptos2019"; then
    break
  fi
  if [ "$attempt" = "5" ]; then
    echo "APTOS download failed after 5 attempts"
    exit 1
  fi
  sleep $((attempt * 20))
done
unzip -n "$ROOT/aptos2019/aptos2019-blindness-detection.zip" -d "$ROOT/aptos2019"

echo "APTOS downloaded to $ROOT/aptos2019"
find "$ROOT/aptos2019" -maxdepth 2 -type f | head -20
