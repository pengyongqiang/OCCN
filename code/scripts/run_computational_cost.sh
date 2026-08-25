#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT/env.sh"
cd "$MAD_ROOT"

CLASS_NAME="${CLASS_NAME:-bagel}"
GPU="${GPU:-0}"
WARMUP="${WARMUP:-20}"
REPEATS="${REPEATS:-100}"

python "$ROOT/code/profile_computational_cost.py" \
  --dataset_path "$MAD_ROOT/datasets/mvtec3d" \
  --checkpoint_folder "$ROOT/checkpoints/mvtec3d_miiad_seed42_250ep_pointnet2/r70" \
  --train_split_dir "$ROOT/splits/mvtec3d_miiad_seed42/r70/both_missing/train" \
  --class_name "$CLASS_NAME" \
  --output_folder "$ROOT/results/stability" \
  --epochs_no 250 \
  --batch_size 4 \
  --seed 42 \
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
