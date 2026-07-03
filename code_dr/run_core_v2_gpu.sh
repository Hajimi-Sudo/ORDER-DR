#!/usr/bin/env bash
set -euo pipefail

cd /root/t2dm_mimic_experiment
export PATH=/root/miniconda3/bin:$PATH
export PYTHONPATH=experiment/code_dr
export OMP_NUM_THREADS=4

DATA_ROOT="${DATA_ROOT:-data/dr/aptos2019}"
IMAGE_DIR="${IMAGE_DIR:-train_images}"
EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-8}"
BATCH_SIZE="${BATCH_SIZE:-24}"
IMAGE_SIZE="${IMAGE_SIZE:-384}"
WORKERS="${WORKERS:-6}"
LR="${LR:-0.0002}"
SEEDS="${SEEDS:-20260617 20260618}"

mkdir -p experiment/results_dr experiment/logs

run_one() {
  local model="$1"
  local out="$2"
  local seed="$3"
  shift 3
  if [[ -f "$out/best.pt" && -f "$out/valid_predictions.csv" && -f "$out/test_predictions.csv" ]]; then
    echo "SKIP existing out=$out"
    return 0
  fi
  mkdir -p "$out"
  echo "RUN v2 model=$model seed=$seed out=$out image_size=$IMAGE_SIZE batch=$BATCH_SIZE lr=$LR extra=$*"
  python experiment/code_dr/train_dr.py \
    --mode train \
    --model "$model" \
    --pretrained \
    --data-root "$DATA_ROOT" \
    --csv train.csv \
    --image-dir "$IMAGE_DIR" \
    --output-dir "$out" \
    --epochs "$EPOCHS" \
    --patience "$PATIENCE" \
    --batch-size "$BATCH_SIZE" \
    --image-size "$IMAGE_SIZE" \
    --lr "$LR" \
    --num-workers "$WORKERS" \
    --seed "$seed" \
    "$@"
}

for seed in $SEEDS; do
  run_one efficientnet_b0 "experiment/results_dr/paper_v2_efficientnet_b0_balanced_384_seed${seed}" "$seed" --class-balanced
  run_one lors_efficientnet_b0 "experiment/results_dr/paper_v2_lors_efficientnet_b0_balanced_384_seed${seed}" "$seed" --class-balanced
done

echo "CORE_DR_V2_GPU_TRAINING_DONE"
