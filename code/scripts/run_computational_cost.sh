#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT/env.sh"
cd "$MAD_ROOT"

CLASS_NAME="${CLASS_NAME:-bagel}"
GPU="${GPU:-0}"
WARMUP="${WARMUP:-20}"
REPEATS="${REPEATS:-100}"
SPLIT_SEED="${SPLIT_SEED:-42}"
EPOCHS="${EPOCHS:-250}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SEED="${SEED:-$SPLIT_SEED}"

python "$ROOT/code/profile_computational_cost.py" \
  --dataset_path "$MAD_ROOT/datasets/mvtec3d" \
  --checkpoint_folder "$ROOT/checkpoints/mvtec3d_miiad_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2/r70" \
  --train_split_dir "$ROOT/splits/mvtec3d_miiad_seed${SPLIT_SEED}/r70/both_missing/train" \
  --class_name "$CLASS_NAME" \
  --output_folder "$ROOT/results/stability" \
  --epochs_no "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --seed "$SEED" \
  --memory_resolution 28 \
  --memory_max_tokens 20000 \
  --memory_chunk_size 4096 \
  --rgb_support_power 2.0 \
  --xyz_support_power 1.0 \
  --softmax_temperature 0.25 \
  --topk_frac 0.01 \
  --warmup "$WARMUP" \
  --repeats "$REPEATS" \
  --device "cuda:$GPU" \
  --disable_progress
