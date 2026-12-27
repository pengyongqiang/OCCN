#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT/env.sh"
cd "$MAD_ROOT"

DATASET="${1:-all}"
EPOCHS="${EPOCHS:-250}"
BATCH_SIZE="${BATCH_SIZE:-4}"
RESULT_ROOT="${OCCN_MAIN_OUTPUT_ROOT:-$ROOT/results/main_result}"
if [ "${OCCN_ALLOW_RESULT_OVERWRITE:-0}" != "1" ] && {
  [ -e "$RESULT_ROOT/occn_main_mean.csv" ] ||
  [ -e "$RESULT_ROOT/occn_main_per_class.csv" ] ||
  [ -d "$RESULT_ROOT/raw" ]
}; then
  echo "OCCN result directory already contains scores: $RESULT_ROOT" >&2
  echo "Set OCCN_MAIN_OUTPUT_ROOT to a fresh directory, or explicitly allow overwrite." >&2
  exit 2
fi
SPLIT_SEED="${SPLIT_SEED:-42}"
SEED="${SEED:-$SPLIT_SEED}"

run_dataset() {
  local dataset="$1"
  local dataset_path complete_ckpt miiad_ckpt split_root
  local classes=()
  if [ "$dataset" = "mvtec3d" ]; then
    dataset_path="$MAD_ROOT/datasets/mvtec3d"
    complete_ckpt="$ROOT/checkpoints/mvtec3d_0pct_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2"
    miiad_ckpt="$ROOT/checkpoints/mvtec3d_miiad_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2"
    split_root="$ROOT/splits/mvtec3d_miiad_seed${SPLIT_SEED}"
    classes=(bagel cable_gland carrot cookie dowel foam peach potato rope tire)
  elif [ "$dataset" = "eyecandies" ]; then
    dataset_path="$MAD_ROOT/datasets/eyecandies"
    complete_ckpt="$ROOT/checkpoints/eyecandies_0pct_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2"
    miiad_ckpt="$ROOT/checkpoints/eyecandies_miiad_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2"
    split_root="$ROOT/splits/eyecandies_miiad_seed${SPLIT_SEED}"
    classes=(CandyCane ChocolateCookie ChocolatePraline Confetto GummyBear HazelnutTruffle LicoriceSandwich Lollipop Marshmallow PeppermintCandy)
  else
    echo "Unsupported dataset: $dataset" >&2
    exit 2
  fi

  run_eval "$dataset" 0 0.0 complete "$complete_ckpt" "" "" "$dataset_path" "${classes[@]}"
  for rate in 30 50 70; do
    local missing_rate
    case "$rate" in
      30) missing_rate=0.30 ;;
      50) missing_rate=0.50 ;;
      70) missing_rate=0.70 ;;
    esac
    for scenario in rgb_missing pc_missing both_missing; do
      run_eval "$dataset" "$rate" "$missing_rate" "$scenario" "$miiad_ckpt/r${rate}" \
        "$split_root/r${rate}/${scenario}/train" "$split_root/r${rate}/${scenario}/test" "$dataset_path" "${classes[@]}"
    done
  done
}

run_eval() {
  local dataset="$1" rate="$2" missing_rate="$3" scenario="$4" ckpt="$5" train_dir="$6" test_dir="$7" dataset_path="$8"
  shift 8
  local classes=("$@")
  local tag="${dataset}_r${rate}_${scenario}_${EPOCHS}ep_pointnet2"
  local out="$RESULT_ROOT/raw/$tag"
  local split_args=()
  if [ -n "$train_dir" ]; then
    split_args=(--train_split_dir "$train_dir" --test_split_dir "$test_dir")
  fi
  python "$ROOT/code/evaluate_occn_variants.py" \
    --dataset_path "$dataset_path" \
    --checkpoint_folder "$ckpt" \
    "${split_args[@]}" \
    --classes "${classes[@]}" \
    --epochs_no "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --missing_rate "$missing_rate" \
    --seed "$SEED" \
    --memory_resolution 28 \
    --memory_max_tokens 20000 \
    --rgb_support_power 2.0 \
    --xyz_support_power 1.0 \
    --softmax_temperature 0.25 \
    --reliability_bootstrap_reps 512 \
    --rgb_foreground_image_only \
    --disable_progress \
    --output_folder "$out"
}

case "$DATASET" in
  mvtec3d|eyecandies) run_dataset "$DATASET" ;;
  all)
    run_dataset mvtec3d
    run_dataset eyecandies
    ;;
  *) echo "Usage: $0 [mvtec3d|eyecandies|all]" >&2; exit 2 ;;
esac

python - "$DATASET" "$RESULT_ROOT" <<'PY'
import csv
import sys
from pathlib import Path

requested = sys.argv[1]
raw_root = Path(sys.argv[2]) / "raw"
out_root = Path(sys.argv[2])
metric_fields = ["I_AUROC", "AUPRO", "AUPRO_10", "AUPRO_5", "AUPRO_1", "P_AUROC"]
dataset_names = {"mvtec3d": "MVTec 3D-AD", "eyecandies": "Eyecandies"}
scenario_order = {"complete": 0, "rgb_missing": 1, "pc_missing": 2, "both_missing": 3}

def dataset_key(source):
    if source.startswith("mvtec3d_"):
        return "mvtec3d"
    if source.startswith("eyecandies_"):
        return "eyecandies"
    return ""

def parse_condition(condition):
    if condition == "0_complete":
        return 0, "complete"
    rate, scenario = condition.split("_", 1)
    return int(rate), scenario

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

mean_rows = []
class_rows = []
for mean_path in sorted(raw_root.glob("*/variant_results_mean.csv")):
    source = mean_path.parent.name
    dkey = dataset_key(source)
    if not dkey or (requested != "all" and dkey != requested):
        continue
    with mean_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != "occn" or f"_r{row['condition_key']}_" not in source:
                continue
            rate, scenario = parse_condition(row["condition_key"])
            mean_rows.append({
                "dataset_key": dkey,
                "dataset": dataset_names[dkey],
                "missing_rate": rate,
                "scenario": scenario,
                "condition_key": row["condition_key"],
                "variant": "occn",
                "source_folder": source,
                **{field: row[field] for field in metric_fields},
            })
    per_path = mean_path.parent / "variant_results_per_class.csv"
    if per_path.exists():
        with per_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["variant"] != "occn" or f"_r{row['condition_key']}_" not in source:
                    continue
                rate, scenario = parse_condition(row["condition_key"])
                class_rows.append({
                    "dataset_key": dkey,
                    "dataset": dataset_names[dkey],
                    "missing_rate": rate,
                    "scenario": scenario,
                    "condition_key": row["condition_key"],
                    "class": row["class"],
                    "variant": "occn",
                    "source_folder": source,
                    **{field: row[field] for field in metric_fields},
                })

sort_key = lambda row: (row["dataset_key"], int(row["missing_rate"]), scenario_order[row["scenario"]], row.get("class", ""))
mean_rows.sort(key=sort_key)
class_rows.sort(key=sort_key)
write_csv(out_root / "occn_main_mean.csv", mean_rows, ["dataset_key", "dataset", "missing_rate", "scenario", "condition_key", "variant", "source_folder"] + metric_fields)
write_csv(out_root / "occn_main_per_class.csv", class_rows, ["dataset_key", "dataset", "missing_rate", "scenario", "condition_key", "class", "variant", "source_folder"] + metric_fields)
print(f"WROTE {out_root / 'occn_main_mean.csv'}")
print(f"WROTE {out_root / 'occn_main_per_class.csv'}")
PY
