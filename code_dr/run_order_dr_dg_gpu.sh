#!/usr/bin/env bash
set -euo pipefail

cd /root/t2dm_mimic_experiment
export PATH=/root/miniconda3/bin:$PATH
export PYTHONPATH=experiment/code_dr
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

DATA_ROOT="${DATA_ROOT:-data/dr/aptos2019}"
IMAGE_DIR="${IMAGE_DIR:-train_images}"
EXTERNAL_ROOT="${EXTERNAL_ROOT:-data/dr/messidor2}"
EXTERNAL_IMAGE_DIR="${EXTERNAL_IMAGE_DIR:-messidor-2/messidor-2/preprocess}"
EPOCHS="${EPOCHS:-28}"
PATIENCE="${PATIENCE:-7}"
BATCH_SIZE="${BATCH_SIZE:-8}"
IMAGE_SIZE="${IMAGE_SIZE:-448}"
WORKERS="${WORKERS:-6}"
LR="${LR:-0.0001}"
SEEDS="${SEEDS:-20260617}"

mkdir -p experiment/results_dr experiment/logs

run_one() {
  local seed="$1"
  local out="experiment/results_dr/paper_dg_order_dr_dg_convnext_tiny_${IMAGE_SIZE}_seed${seed}"
  if [[ -f "$out/best.pt" && -f "$out/valid_predictions.csv" && -f "$out/test_predictions.csv" ]]; then
    echo "SKIP existing out=$out"
    return 0
  fi
  mkdir -p "$out"
  echo "RUN ORDER-DR-DG seed=$seed out=$out image_size=$IMAGE_SIZE batch=$BATCH_SIZE lr=$LR epochs=$EPOCHS"
  python experiment/code_dr/train_dr.py \
    --mode train \
    --model order_dr_dg_convnext_tiny \
    --pretrained \
    --class-balanced \
    --augmentation dg \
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
    --seed "$seed"
}

for seed in $SEEDS; do
  run_one "$seed"
done

python experiment/code_dr/evaluate_core_v2.py \
  --results-root experiment/results_dr \
  --external-root "$EXTERNAL_ROOT" \
  --external-csv messidor_data.csv \
  --external-image-dir "$EXTERNAL_IMAGE_DIR" \
  --output-dir experiment/results_dr/order_dr_dg_eval \
  --image-size "$IMAGE_SIZE" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$WORKERS" \
  --pattern "paper_dg_order_dr_dg_convnext_tiny_${IMAGE_SIZE}_seed*"

echo "ORDER_DR_DG_DONE"
