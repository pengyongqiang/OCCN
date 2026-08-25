#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT/env.sh"
cd "$OCCN_ROOT"

DATASET="${1:-all}"
EPOCHS="${EPOCHS:-250}"
BATCH_SIZE="${BATCH_SIZE:-4}"
TRAIN_SEED="${TRAIN_SEED:-115}"
SPLIT_SEED="${SPLIT_SEED:-42}"
FORCE_TRAIN="${FORCE_TRAIN:-0}"

checkpoint_pair_exists() {
  local checkpoint_root="$1" class_name="$2"
  local suffix="${class_name}_${EPOCHS}ep_${BATCH_SIZE}bs.pth"
  [ -f "$checkpoint_root/$class_name/CFM_2Dto3D_$suffix" ] && \
    [ -f "$checkpoint_root/$class_name/CFM_3Dto2D_$suffix" ]
}

train_class() {
  local dataset_path="$1" checkpoint_root="$2" class_name="$3" split_file="${4:-}"
  if [ "$FORCE_TRAIN" != "1" ] && checkpoint_pair_exists "$checkpoint_root" "$class_name"; then
    echo "SKIP existing checkpoints: $checkpoint_root/$class_name"
    return
  fi

  split_args=()
  if [ -n "$split_file" ]; then
    split_args=(--train_indices_file "$split_file")
  fi
  python "$ROOT/code/train_crossmodal_maps.py" \
    --dataset_path "$dataset_path" \
    --checkpoint_savepath "$checkpoint_root" \
    --class_name "$class_name" \
    --epochs_no "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --seed "$TRAIN_SEED" \
    "${split_args[@]}"
}

train_dataset() {
  local dataset="$1" dataset_path complete_root miiad_root split_root
  local classes=()
  if [ "$dataset" = "mvtec3d" ]; then
    dataset_path="$OCCN_ROOT/datasets/mvtec3d"
    complete_root="$OCCN_ROOT/checkpoints/mvtec3d_0pct_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2"
    miiad_root="$OCCN_ROOT/checkpoints/mvtec3d_miiad_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2"
    split_root="$OCCN_ROOT/splits/mvtec3d_miiad_seed${SPLIT_SEED}"
    classes=(bagel cable_gland carrot cookie dowel foam peach potato rope tire)
  elif [ "$dataset" = "eyecandies" ]; then
    dataset_path="$OCCN_ROOT/datasets/eyecandies"
    complete_root="$OCCN_ROOT/checkpoints/eyecandies_0pct_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2"
    miiad_root="$OCCN_ROOT/checkpoints/eyecandies_miiad_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2"
    split_root="$OCCN_ROOT/splits/eyecandies_miiad_seed${SPLIT_SEED}"
    classes=(CandyCane ChocolateCookie ChocolatePraline Confetto GummyBear HazelnutTruffle LicoriceSandwich Lollipop Marshmallow PeppermintCandy)
  else
    echo "Unsupported dataset: $dataset" >&2
    exit 2
  fi

  for class_name in "${classes[@]}"; do
    train_class "$dataset_path" "$complete_root" "$class_name"
  done
  for rate in 30 50 70; do
    for class_name in "${classes[@]}"; do
      train_class \
        "$dataset_path" \
        "$miiad_root/r${rate}" \
        "$class_name" \
        "$split_root/r${rate}/cfm_complete/${class_name}.json"
    done
  done
}

case "$DATASET" in
  mvtec3d|eyecandies) train_dataset "$DATASET" ;;
  all)
    train_dataset mvtec3d
    train_dataset eyecandies
    ;;
  *) echo "Usage: $0 [mvtec3d|eyecandies|all]" >&2; exit 2 ;;
esac
