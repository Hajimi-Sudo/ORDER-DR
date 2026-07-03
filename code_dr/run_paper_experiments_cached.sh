#!/usr/bin/env bash
set -euo pipefail

cd /root/t2dm_mimic_experiment
export PATH=/root/miniconda3/bin:$PATH
export PYTHONPATH=experiment/code_dr
export OMP_NUM_THREADS=4

DATA_ROOT="${DATA_ROOT:-data/dr/aptos2019}"
IMAGE_DIR="${IMAGE_DIR:-train_images_224}"
EPOCHS="${EPOCHS:-30}"
BATCH_SIZE="${BATCH_SIZE:-48}"
IMAGE_SIZE="${IMAGE_SIZE:-224}"
WORKERS="${WORKERS:-6}"
SEEDS="${SEEDS:-20260617 20260618 20260619}"
RESULT_PREFIX="${RESULT_PREFIX:-paper_cached}"

mkdir -p experiment/results_dr experiment/logs

run_one() {
  local model="$1"
  local out="$2"
  local seed="$3"
  shift 3
  echo "RUN cached model=$model seed=$seed out=$out extra=$*"
  python experiment/code_dr/train_dr.py \
    --mode train \
    --model "$model" \
    --pretrained \
    --data-root "$DATA_ROOT" \
    --csv train.csv \
    --image-dir "$IMAGE_DIR" \
    --output-dir "$out" \
    --epochs "$EPOCHS" \
    --patience 8 \
    --batch-size "$BATCH_SIZE" \
    --image-size "$IMAGE_SIZE" \
    --num-workers "$WORKERS" \
    --seed "$seed" \
    "$@"
}

for seed in $SEEDS; do
  run_one resnet18 "experiment/results_dr/${RESULT_PREFIX}_resnet18_pretrained_seed${seed}" "$seed"
  run_one efficientnet_b0 "experiment/results_dr/${RESULT_PREFIX}_efficientnet_b0_pretrained_seed${seed}" "$seed"
  run_one resnet18 "experiment/results_dr/${RESULT_PREFIX}_resnet18_balanced_seed${seed}" "$seed" --class-balanced
  run_one efficientnet_b0 "experiment/results_dr/${RESULT_PREFIX}_efficientnet_b0_balanced_seed${seed}" "$seed" --class-balanced
  run_one lors_resnet18 "experiment/results_dr/${RESULT_PREFIX}_lors_resnet18_balanced_seed${seed}" "$seed" --class-balanced
  run_one lors_efficientnet_b0 "experiment/results_dr/${RESULT_PREFIX}_lors_efficientnet_b0_balanced_seed${seed}" "$seed" --class-balanced
done
