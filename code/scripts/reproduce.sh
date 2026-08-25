#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT/env.sh"
cd "$OCCN_ROOT"

MODE="${1:-quick}"
SCOPE="${2:-main}"
DATASET="${DATASET:-all}"

run_experiments() {
  if [ "$SCOPE" = "main" ]; then
    bash "$ROOT/code/scripts/run_main_experiments.sh" "$DATASET"
  elif [ "$SCOPE" = "all" ]; then
    bash "$ROOT/code/scripts/run_main_experiments.sh" "$DATASET"
    bash "$ROOT/code/scripts/run_ablation_experiments.sh" mvtec3d
    bash "$ROOT/code/scripts/run_stability_experiments.sh" mvtec3d
    bash "$ROOT/code/scripts/run_computational_cost.sh"
  else
    echo "Unsupported scope: $SCOPE (expected main or all)" >&2
    exit 2
  fi
}

case "$MODE" in
  quick)
    python "$ROOT/code/src/verify_reproduction_assets.py" \
      --mode quick --dataset "$DATASET"
    run_experiments
    ;;
  full)
    if [ "${CONFIRM_FULL_REPRODUCTION:-0}" != "1" ]; then
      echo "Full reproduction preprocesses both datasets and retrains all mappings." >&2
      echo "Set CONFIRM_FULL_REPRODUCTION=1 after reviewing README.md." >&2
      exit 2
    fi
    python "$ROOT/code/src/verify_reproduction_assets.py" \
      --mode full --dataset "$DATASET"
    bash "$ROOT/code/scripts/prepare_datasets.sh" "$DATASET"
    bash "$ROOT/code/scripts/create_all_splits.sh" "$DATASET"
    FORCE_TRAIN=1 bash "$ROOT/code/scripts/train_all_checkpoints.sh" "$DATASET"
    python "$ROOT/code/src/verify_reproduction_assets.py" \
      --mode quick --dataset "$DATASET" --strict_markers
    run_experiments
    ;;
  *) echo "Usage: $0 [quick|full] [main|all]" >&2; exit 2 ;;
esac
