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
EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-8}"
BATCH_SIZE="${BATCH_SIZE:-24}"
IMAGE_SIZE="${IMAGE_SIZE:-384}"
WORKERS="${WORKERS:-6}"
LR="${LR:-0.0002}"
SEEDS="${SEEDS:-20260617}"
VARIANTS="${VARIANTS:-standard dg}"

mkdir -p experiment/results_dr experiment/logs

run_one() {
  local seed="$1"
  local augmentation="$2"
  local suffix="$augmentation"
  local out="experiment/results_dr/paper_cora_dr_efficientnet_b0_${suffix}_${IMAGE_SIZE}_seed${seed}"
  if [[ -f "$out/best.pt" && -f "$out/valid_predictions.csv" && -f "$out/test_predictions.csv" ]]; then
    echo "SKIP existing out=$out"
    return 0
  fi
  mkdir -p "$out"
  echo "RUN CORA-DR seed=$seed augmentation=$augmentation out=$out image_size=$IMAGE_SIZE batch=$BATCH_SIZE lr=$LR epochs=$EPOCHS"
  python experiment/code_dr/train_dr.py \
    --mode train \
    --model cora_dr_efficientnet_b0 \
    --pretrained \
    --class-balanced \
    --augmentation "$augmentation" \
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
  for variant in $VARIANTS; do
    run_one "$seed" "$variant"
  done
done

python experiment/code_dr/evaluate_core_v2.py \
  --results-root experiment/results_dr \
  --external-root "$EXTERNAL_ROOT" \
  --external-csv messidor_data.csv \
  --external-image-dir "$EXTERNAL_IMAGE_DIR" \
  --output-dir experiment/results_dr/cora_dr_eval \
  --image-size "$IMAGE_SIZE" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$WORKERS" \
  --pattern "paper_cora_dr_efficientnet_b0_*_${IMAGE_SIZE}_seed*"

echo "CORA_DR_DONE"
