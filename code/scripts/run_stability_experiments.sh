#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT/env.sh"
cd "$MAD_ROOT"

DATASET="${1:-mvtec3d}"
EPOCHS="${EPOCHS:-250}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SPLIT_SEED="${SPLIT_SEED:-42}"
RATE=70
SCENARIO=both_missing
SEEDS=(7 21 42 84 123)
QUANTILES=(${QUANTILES_OVERRIDE:-0.80 0.85 0.90 0.95 0.99})
FAMILIES="${FAMILIES:-memory seed quantile topk}"

has_family() {
  [[ " $FAMILIES " == *" $1 "* ]]
}

run_dataset() {
  local dataset="$1"
  local dataset_path checkpoint_root split_root
  local classes=()
  if [ "$dataset" = "mvtec3d" ]; then
    dataset_path="$MAD_ROOT/datasets/mvtec3d"
    checkpoint_root="$ROOT/checkpoints/mvtec3d_miiad_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2/r70"
    split_root="$ROOT/splits/mvtec3d_miiad_seed${SPLIT_SEED}"
    classes=(bagel cable_gland carrot cookie dowel foam peach potato rope tire)
  elif [ "$dataset" = "eyecandies" ]; then
    dataset_path="$MAD_ROOT/datasets/eyecandies"
    checkpoint_root="$ROOT/checkpoints/eyecandies_miiad_seed${SPLIT_SEED}_${EPOCHS}ep_pointnet2/r70"
    split_root="$ROOT/splits/eyecandies_miiad_seed${SPLIT_SEED}"
    classes=(CandyCane ChocolateCookie ChocolatePraline Confetto GummyBear HazelnutTruffle LicoriceSandwich Lollipop Marshmallow PeppermintCandy)
  else
    echo "Unsupported dataset: $dataset" >&2
    exit 2
  fi

  if has_family memory; then
    for memory in 5000 10000 20000 40000; do
      run_eval "$dataset" "$dataset_path" "$checkpoint_root" "$split_root" "$memory" 0.25 0.95 "$SPLIT_SEED" "sensitivity" "${classes[@]}"
    done
  fi
  if has_family seed; then
    for seed in "${SEEDS[@]}"; do
      run_eval "$dataset" "$dataset_path" "$checkpoint_root" "$split_root" 20000 0.25 0.95 "$seed" "seed" "${classes[@]}"
    done
  fi
  if has_family quantile; then
    for quantile in "${QUANTILES[@]}"; do
      run_eval "$dataset" "$dataset_path" "$checkpoint_root" "$split_root" 20000 0.25 "$quantile" "$SPLIT_SEED" "quantile" "${classes[@]}"
    done
  fi
  if has_family topk; then
    run_topk_eval "$dataset" "$dataset_path" "$checkpoint_root" "$split_root" "${classes[@]}"
  fi
}

run_eval() {
  local dataset="$1" dataset_path="$2" ckpt="$3" split_root="$4" memory="$5" temp="$6" quantile="$7" seed="$8" family="$9"
  shift 9
  local classes=("$@")
  local temp_tag="${temp/./}"
  local tag
  if [ "$family" = "seed" ]; then
    tag="${dataset}_r70_both_seed${seed}"
    out="$ROOT/results/stability/raw/seed/$tag"
  elif [ "$family" = "quantile" ]; then
    local quantile_tag="${quantile/./p}"
    tag="${dataset}_r70_both_quantile${quantile_tag}"
    out="$ROOT/results/stability/raw/quantile/$tag"
  else
    tag="${dataset}_r70_both_memory${memory}_temp${temp_tag}"
    out="$ROOT/results/stability/raw/sensitivity/$tag"
  fi
  python "$ROOT/code/evaluate_occn_variants.py" \
    --dataset_path "$dataset_path" \
    --checkpoint_folder "$ckpt" \
    --train_split_dir "$split_root/r70/$SCENARIO/train" \
    --test_split_dir "$split_root/r70/$SCENARIO/test" \
    --classes "${classes[@]}" \
    --epochs_no "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --missing_rate 0.70 \
    --seed "$seed" \
    --memory_resolution 28 \
    --memory_max_tokens "$memory" \
    --rgb_support_power 2.0 \
    --xyz_support_power 1.0 \
    --softmax_temperature "$temp" \
    --quantile_level "$quantile" \
    --reliability_bootstrap_reps 512 \
    --rgb_foreground_image_only \
    --disable_progress \
    --output_folder "$out"
}

run_topk_eval() {
  local dataset="$1" dataset_path="$2" ckpt="$3" split_root="$4"
  shift 4
  local classes=("$@")
  local out="$ROOT/results/stability/raw/topk/${dataset}_r70_both_topk_sweep"
  python "$ROOT/code/evaluate_occn_variants.py" \
    --dataset_path "$dataset_path" \
    --checkpoint_folder "$ckpt" \
    --train_split_dir "$split_root/r70/$SCENARIO/train" \
    --test_split_dir "$split_root/r70/$SCENARIO/test" \
    --classes "${classes[@]}" \
    --epochs_no "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --missing_rate 0.70 \
    --seed "$SPLIT_SEED" \
    --memory_resolution 28 \
    --memory_max_tokens 20000 \
    --rgb_support_power 2.0 \
    --xyz_support_power 1.0 \
    --softmax_temperature 0.25 \
    --quantile_level 0.95 \
    --topk_fracs 0.005 0.01 0.02 0.05 0.10 \
    --metric_conditions 70_both_missing \
    --reliability_bootstrap_reps 512 \
    --rgb_foreground_image_only \
    --disable_progress \
    --output_folder "$out"
}

if [ "${AGGREGATE_ONLY:-0}" != "1" ]; then
  case "$DATASET" in
    mvtec3d|eyecandies) run_dataset "$DATASET" ;;
    all)
      run_dataset mvtec3d
      run_dataset eyecandies
      ;;
    *) echo "Usage: $0 [mvtec3d|eyecandies|all]" >&2; exit 2 ;;
  esac
fi

python - "$ROOT" "$DATASET" <<'PY'
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
requested = sys.argv[2]
out_root = root / "results" / "stability"
metric_fields = ["I_AUROC", "AUPRO", "AUPRO_10", "AUPRO_5", "AUPRO_1", "P_AUROC"]
dataset_names = {"mvtec3d": "MVTec 3D-AD", "eyecandies": "Eyecandies"}

def dataset_key(source):
    if source.startswith("mvtec3d_"):
        return "mvtec3d"
    if source.startswith("eyecandies_"):
        return "eyecandies"
    return ""

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

sensitivity_rows = []
for mean_path in sorted((out_root / "raw" / "sensitivity").glob("*/variant_results_mean.csv")):
    source = mean_path.parent.name
    dkey = dataset_key(source)
    if not dkey or (requested != "all" and dkey != requested):
        continue
    parts = source.split("_")
    memory = int([p for p in parts if p.startswith("memory")][0].replace("memory", ""))
    temp_token = [p for p in parts if p.startswith("temp")][0].replace("temp", "")
    temperature = float(temp_token) / (10 ** (len(temp_token) - 1))
    with mean_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row["variant"] == "occn"
                and row["condition_key"] == "70_both_missing"
                and memory in {5000, 10000, 20000, 40000}
                and abs(temperature - 0.25) < 1e-9
            ):
                sensitivity_rows.append({
                    "dataset_key": dkey,
                    "dataset": dataset_names[dkey],
                    "missing_rate": 70,
                    "scenario": "both_missing",
                    "condition_key": "70_both_missing",
                    "memory_max_tokens": memory,
                    "softmax_temperature": temperature,
                    "variant": "occn",
                    "source_folder": source,
                    **{field: row[field] for field in metric_fields},
                })
memory_output = out_root / "memory_sensitivity.csv"
if sensitivity_rows:
    write_csv(memory_output, sensitivity_rows, ["dataset_key", "dataset", "missing_rate", "scenario", "condition_key", "memory_max_tokens", "softmax_temperature", "variant", "source_folder"] + metric_fields)
else:
    sensitivity_rows = read_csv(memory_output)

quantile_rows = []
target_quantiles = {0.80, 0.85, 0.90, 0.95, 0.99}
for mean_path in sorted((out_root / "raw" / "quantile").glob("*/variant_results_mean.csv")):
    source = mean_path.parent.name
    dkey = dataset_key(source)
    if not dkey or (requested != "all" and dkey != requested):
        continue
    token = source.rsplit("quantile", 1)[1].replace("p", ".")
    quantile = float(token)
    if quantile not in target_quantiles:
        continue
    with mean_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] == "occn" and row["condition_key"] == "70_both_missing":
                quantile_rows.append({
                    "dataset_key": dkey,
                    "dataset": dataset_names[dkey],
                    "missing_rate": 70,
                    "scenario": "both_missing",
                    "condition_key": "70_both_missing",
                    "quantile_level": quantile,
                    "variant": "occn",
                    "source_folder": source,
                    **{field: row[field] for field in metric_fields},
                })
quantile_output = out_root / "quantile_sensitivity.csv"
if quantile_rows:
    write_csv(quantile_output, quantile_rows, ["dataset_key", "dataset", "missing_rate", "scenario", "condition_key", "quantile_level", "variant", "source_folder"] + metric_fields)
else:
    quantile_rows = read_csv(quantile_output)

topk_rows = []
for mean_path in sorted((out_root / "raw" / "topk").glob("*/variant_results_mean.csv")):
    source = mean_path.parent.name
    dkey = dataset_key(source)
    if not dkey or (requested != "all" and dkey != requested):
        continue
    with mean_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["variant"].startswith("occn_topk_") and row["condition_key"] == "70_both_missing":
                topk = float(row["variant"].rsplit("_", 1)[1].replace("p", "."))
                topk_rows.append({
                    "dataset_key": dkey,
                    "dataset": dataset_names[dkey],
                    "missing_rate": 70,
                    "scenario": "both_missing",
                    "condition_key": "70_both_missing",
                    "topk_frac": topk,
                    "variant": row["variant"],
                    "source_folder": source,
                    **{field: row[field] for field in metric_fields},
                })
topk_output = out_root / "topk_sensitivity.csv"
if topk_rows:
    write_csv(topk_output, topk_rows, ["dataset_key", "dataset", "missing_rate", "scenario", "condition_key", "topk_frac", "variant", "source_folder"] + metric_fields)
else:
    topk_rows = read_csv(topk_output)

seed_rows = []
for mean_path in sorted((out_root / "raw" / "seed").glob("*/variant_results_mean.csv")):
    source = mean_path.parent.name
    dkey = dataset_key(source)
    if not dkey or (requested != "all" and dkey != requested):
        continue
    seed = int(source.rsplit("seed", 1)[1])
    with mean_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] == "occn" and row["condition_key"] == "70_both_missing":
                seed_rows.append({
                    "dataset_key": dkey,
                    "dataset": dataset_names[dkey],
                    "missing_rate": 70,
                    "scenario": "both_missing",
                    "evaluation_seed": seed,
                    "checkpoint_seed": 42,
                    "split_seed": 42,
                    "memory_max_tokens": 20000,
                    "softmax_temperature": 0.25,
                    **{field: row[field] for field in metric_fields},
                })
seed_rows.sort(key=lambda row: (row["dataset_key"], int(row["evaluation_seed"])))
seed_output = out_root / "seed_sensitivity_runs.csv"
if seed_rows:
    write_csv(seed_output, seed_rows, ["dataset_key", "dataset", "missing_rate", "scenario", "evaluation_seed", "checkpoint_seed", "split_seed", "memory_max_tokens", "softmax_temperature"] + metric_fields)
else:
    seed_rows = read_csv(seed_output)

summary_rows = []
grouped = defaultdict(list)
for row in seed_rows:
    grouped[row["dataset_key"]].append(row)
for dkey, rows in grouped.items():
    for metric in metric_fields:
        values = [float(row[metric]) for row in rows]
        summary_rows.append({
            "dataset_key": dkey,
            "dataset": dataset_names[dkey],
            "missing_rate": 70,
            "scenario": "both_missing",
            "metric": metric,
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
            "range": max(values) - min(values),
        })
write_csv(out_root / "seed_sensitivity_summary.csv", summary_rows, ["dataset_key", "dataset", "missing_rate", "scenario", "metric", "mean", "std", "min", "max", "range"])

factor_specs = [
    (
        "memory",
        "memory (5K-40K)",
        [
            row for row in sensitivity_rows
            if row["dataset_key"] == "mvtec3d"
            and int(row["memory_max_tokens"]) in {5000, 10000, 20000, 40000}
            and abs(float(row["softmax_temperature"]) - 0.25) < 1e-9
        ],
    ),
    (
        "quantile",
        "tau (0.80-0.99)",
        [row for row in quantile_rows if row["dataset_key"] == "mvtec3d"],
    ),
    (
        "topk",
        "k (0.5%-10%)",
        [row for row in topk_rows if row["dataset_key"] == "mvtec3d"],
    ),
    (
        "seed",
        "seeds (random 5)",
        [row for row in seed_rows if row["dataset_key"] == "mvtec3d"],
    ),
]
factor_summary_rows = []
for factor, setting, rows in factor_specs:
    if not rows:
        continue
    summary = {
        "dataset_key": "mvtec3d",
        "dataset": dataset_names["mvtec3d"],
        "missing_rate": 70,
        "scenario": "both_missing",
        "factor": factor,
        "setting": setting,
        "num_runs": len(rows),
    }
    for metric in ("I_AUROC", "AUPRO", "P_AUROC"):
        values = [float(row[metric]) for row in rows]
        summary[f"{metric}_mean"] = statistics.fmean(values)
        summary[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
    factor_summary_rows.append(summary)
write_csv(
    out_root / "stability_summary.csv",
    factor_summary_rows,
    [
        "dataset_key", "dataset", "missing_rate", "scenario", "factor", "setting", "num_runs",
        "I_AUROC_mean", "I_AUROC_std", "AUPRO_mean", "AUPRO_std", "P_AUROC_mean", "P_AUROC_std",
    ],
)

print(f"WROTE {out_root / 'memory_sensitivity.csv'}")
print(f"WROTE {out_root / 'quantile_sensitivity.csv'}")
print(f"WROTE {out_root / 'topk_sensitivity.csv'}")
print(f"WROTE {out_root / 'seed_sensitivity_summary.csv'}")
print(f"WROTE {out_root / 'stability_summary.csv'}")
PY
