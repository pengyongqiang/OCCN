#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT/env.sh"
cd "$OCCN_ROOT"

DATASET="${1:-all}"
MVTEC3D_RAW="${MVTEC3D_RAW:-$OCCN_ROOT/datasets/raw/mvtec3d}"
EYECANDIES_RAW="${EYECANDIES_RAW:-$OCCN_ROOT/datasets/raw/eyecandies}"
MVTEC3D_TARGET="${MVTEC3D_TARGET:-$OCCN_ROOT/datasets/mvtec3d}"
EYECANDIES_TARGET="${EYECANDIES_TARGET:-$OCCN_ROOT/datasets/eyecandies}"
OVERWRITE="${OVERWRITE:-0}"

overwrite_args=()
if [ "$OVERWRITE" = "1" ]; then
  overwrite_args=(--overwrite)
fi

prepare_mvtec3d() {
  python "$ROOT/code/processing/preprocess_mvtec.py" \
    --source_dir "$MVTEC3D_RAW" \
    --target_dir "$MVTEC3D_TARGET" \
    "${overwrite_args[@]}"
}

prepare_eyecandies() {
  python "$ROOT/code/processing/preprocess_eyecandies.py" \
    --source_dir "$EYECANDIES_RAW" \
    --target_dir "$EYECANDIES_TARGET" \
    "${overwrite_args[@]}"
}

case "$DATASET" in
  mvtec3d) prepare_mvtec3d ;;
  eyecandies) prepare_eyecandies ;;
  all)
    prepare_mvtec3d
    prepare_eyecandies
    ;;
  *) echo "Usage: $0 [mvtec3d|eyecandies|all]" >&2; exit 2 ;;
esac

