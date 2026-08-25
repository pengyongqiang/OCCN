#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT/env.sh"
cd "$OCCN_ROOT"

DATASET="${1:-all}"
SPLIT_SEED="${SPLIT_SEED:-42}"

create_splits() {
  local dataset="$1"
  python "$ROOT/code/src/create_miiad_splits.py" \
    --dataset "$dataset" \
    --seed "$SPLIT_SEED" \
    --rates 0.30 0.50 0.70
}

case "$DATASET" in
  mvtec3d|eyecandies) create_splits "$DATASET" ;;
  all)
    create_splits mvtec3d
    create_splits eyecandies
    ;;
  *) echo "Usage: $0 [mvtec3d|eyecandies|all]" >&2; exit 2 ;;
esac

