#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT/env.sh"
cd "$MAD_ROOT"

DATASET="${1:-mvtec3d}"
EPOCHS="${EPOCHS:-250}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SPLIT_SEED="${SPLIT_SEED:-42}"
SEED="${SEED:-$SPLIT_SEED}"
ABLATION_RATE="${ABLATION_RATE:-70}"
ABLATION_SCENARIO="${ABLATION_SCENARIO:-both_missing}"
RATES="${RATES:-$ABLATION_RATE}"
SCENARIOS="${SCENARIOS:-$ABLATION_SCENARIO}"
SKIP_AGGREGATION="${SKIP_AGGREGATION:-0}"
AGGREGATE_ONLY="${AGGREGATE_ONLY:-0}"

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

  for rate in $RATES; do
    local missing_rate
    case "$rate" in
      30) missing_rate=0.30 ;;
      50) missing_rate=0.50 ;;
      70) missing_rate=0.70 ;;
    esac
    for scenario in $SCENARIOS; do
      run_variant_eval "$dataset" "$rate" "$missing_rate" "$scenario" "$miiad_ckpt/r${rate}" \
        "$split_root/r${rate}/${scenario}/train" "$split_root/r${rate}/${scenario}/test" "$dataset_path" "${classes[@]}"
    done
  done
}

run_variant_eval() {
  local dataset="$1" rate="$2" missing_rate="$3" scenario="$4" ckpt="$5" train_dir="$6" test_dir="$7" dataset_path="$8"
  shift 8
  local classes=("$@")
  local tag="${dataset}_r${rate}_${scenario}_${EPOCHS}ep_pointnet2"
  local out="$ROOT/results/ablation/raw/standard/$tag"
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
    --include_scale_ablation \
    --include_completion_as_observation \
    --disable_progress \
    --output_folder "$out"
}

if [ "$AGGREGATE_ONLY" != "1" ]; then
  case "$DATASET" in
    mvtec3d|eyecandies) run_dataset "$DATASET" ;;
    all)
      run_dataset mvtec3d
      run_dataset eyecandies
      ;;
    *) echo "Usage: $0 [mvtec3d|eyecandies|all]" >&2; exit 2 ;;
  esac
fi

if [ "$SKIP_AGGREGATION" = "1" ]; then
  exit 0
fi

python - "$ROOT" "$DATASET" "$ABLATION_RATE" "$ABLATION_SCENARIO" <<'PY'
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
requested = sys.argv[2]
target_rate = int(sys.argv[3])
target_scenario = sys.argv[4]
target_scope = f"{target_rate}_{target_scenario}"
raw_root = root / "results" / "ablation" / "raw"
out_root = root / "results" / "ablation"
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

def target_condition(source):
    match = re.match(r"^(?:mvtec3d|eyecandies)_r(\d+)_(rgb_missing|pc_missing|both_missing)_", source)
    return f"{match.group(1)}_{match.group(2)}" if match else ""

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def collect_variant_rows(family):
    mean_rows, class_rows, stat_rows = [], [], []
    for mean_path in sorted((raw_root / family).glob("*/variant_results_mean.csv")):
        source = mean_path.parent.name
        dkey = dataset_key(source)
        if not dkey or (requested != "all" and dkey != requested):
            continue
        with mean_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["condition_key"] != target_condition(source):
                    continue
                rate, scenario = parse_condition(row["condition_key"])
                mean_rows.append({
                    "dataset_key": dkey,
                    "dataset": dataset_names[dkey],
                    "missing_rate": rate,
                    "scenario": scenario,
                    "condition_key": row["condition_key"],
                    "variant": row["variant"],
                    "source_folder": source,
                    **{field: row[field] for field in metric_fields},
                })
        per_path = mean_path.parent / "variant_results_per_class.csv"
        if per_path.exists():
            with per_path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    if row["condition_key"] != target_condition(source):
                        continue
                    rate, scenario = parse_condition(row["condition_key"])
                    class_rows.append({
                        "dataset_key": dkey,
                        "dataset": dataset_names[dkey],
                        "missing_rate": rate,
                        "scenario": scenario,
                        "condition_key": row["condition_key"],
                        "class": row["class"],
                        "variant": row["variant"],
                        "source_folder": source,
                        **{field: row[field] for field in metric_fields},
                    })
        stats_path = mean_path.parent / "component_stats.csv"
        if stats_path.exists():
            with stats_path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    stat_rows.append({
                        "dataset_key": dkey,
                        "dataset": dataset_names[dkey],
                        "source_folder": source,
                        **row,
                    })
    return mean_rows, class_rows, stat_rows

standard_mean, standard_class, component_stats = collect_variant_rows("standard")
reported_variants = {
    "sym_cycle", "sym_support", "equal_fusion", "wo_bootstrap_prior",
    "wo_scale_calibration", "completion_as_observation", "occn",
}
standard_mean = [
    row for row in standard_mean
    if int(row["missing_rate"]) == target_rate
    and row["scenario"] == target_scenario
    and row["variant"] in reported_variants
]
standard_class = [
    row for row in standard_class
    if int(row["missing_rate"]) == target_rate
    and row["scenario"] == target_scenario
    and row["variant"] in reported_variants
]
component_stats = [
    row for row in component_stats
    if f"_r{target_rate}_{target_scenario}_" in row["source_folder"]
]
completion_mean = [
    row for row in standard_mean
    if row["variant"] in {"occn", "completion_as_observation"}
]

sort_key = lambda row: (row["dataset_key"], int(row["missing_rate"]), scenario_order[row["scenario"]], row.get("class", ""), row["variant"])
standard_mean.sort(key=sort_key)
standard_class.sort(key=sort_key)
completion_mean.sort(key=sort_key)
write_csv(out_root / "occn_variant_mean.csv", standard_mean, ["dataset_key", "dataset", "missing_rate", "scenario", "condition_key", "variant", "source_folder"] + metric_fields)
write_csv(out_root / "occn_variant_per_class.csv", standard_class, ["dataset_key", "dataset", "missing_rate", "scenario", "condition_key", "class", "variant", "source_folder"] + metric_fields)
if component_stats:
    write_csv(
        out_root / "component_stats.csv",
        component_stats,
        [
            "dataset_key", "dataset", "source_folder", "class", "evidence",
            "mean", "std", "quantile_level", "quantile_scale", "q95", "q99", "bootstrap_support_prior",
            "bootstrap_log_margin_delta", "bootstrap_delta_se",
        ],
    )
write_csv(out_root / "completion_as_observation_per_setting.csv", completion_mean, ["dataset_key", "dataset", "missing_rate", "scenario", "condition_key", "variant", "source_folder"] + metric_fields)

def summarize(rows):
    out = []
    for row in rows:
        out.append({
            "dataset_key": row["dataset_key"],
            "dataset": row["dataset"],
            "evaluation_scope": target_scope,
            "variant": row["variant"],
            **{metric: float(row[metric]) for metric in metric_fields},
        })
    return out

variant_summary = summarize(standard_mean)
variant_summary.sort(key=lambda row: (row["dataset_key"], row["variant"]))
write_csv(out_root / "occn_variant_summary.csv", variant_summary, ["dataset_key", "dataset", "evaluation_scope", "variant"] + metric_fields)

completion_summary_rows = summarize(completion_mean)
delta_rows = []
by_dataset = defaultdict(dict)
for row in completion_summary_rows:
    by_dataset[row["dataset_key"]][row["variant"]] = row
for dkey, variants in by_dataset.items():
    if "occn" in variants and "completion_as_observation" in variants:
        delta = {
            "dataset_key": dkey,
            "dataset": dataset_names[dkey],
            "evaluation_scope": target_scope,
            "variant": "completion_minus_occn",
        }
        for metric in metric_fields:
            delta[metric] = float(variants["completion_as_observation"][metric]) - float(variants["occn"][metric])
        delta_rows.append(delta)
completion_summary = completion_summary_rows + delta_rows
completion_summary.sort(key=lambda row: (row["dataset_key"], row["variant"]))
write_csv(out_root / "completion_as_observation_summary.csv", completion_summary, ["dataset_key", "dataset", "evaluation_scope", "variant"] + metric_fields)

labels = [
    ("w/o E_m", "sym_cycle", "1", "0", "0", "-", "-", "-", "-"),
    ("w/o E_c", "sym_support", "0", "1", "0", "-", "-", "-", "-"),
    ("equal fusion", "equal_fusion", "1", "1", "0", "1", "0", "0", "0"),
    ("w/o Bootstrap prior", "wo_bootstrap_prior", "1", "1", "0", "1", "1", "0", "1"),
    ("w/o scale calibration", "wo_scale_calibration", "1", "1", "0", "0", "1", "1", "1"),
    ("completion as obs.", "completion_as_observation", "0", "1", "1", "1", "1", "1", "1"),
    ("OCCN", "occn", "1", "1", "0", "1", "1", "1", "1"),
]
summary_lookup = {(row["dataset_key"], row["variant"]): row for row in variant_summary + completion_summary_rows}

# Keep paired OCCN values in the raw and summary CSVs for reproducibility, while
# using the paper's main-protocol OCCN row as the reference in the display table.
main_result_path = root / "results" / "main_result" / "occn_main_mean.csv"
if main_result_path.exists():
    with main_result_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row["dataset_key"] == "mvtec3d"
                and int(row["missing_rate"]) == target_rate
                and row["scenario"] == target_scenario
            ):
                summary_lookup[("mvtec3d", "occn")] = row
                break

table_rows = []
for label, variant, ec, em, ehat, q95, adaptive, bootstrap_prior, agreement in labels:
    source = summary_lookup.get(("mvtec3d", variant))
    if not source:
        continue
    table_rows.append({
        "dataset_key": "mvtec3d",
        "dataset": "MVTec 3D-AD",
        "variant_label": label,
        "variant": variant,
        "E_c": ec,
        "E_m": em,
        "E_hat_m": ehat,
        "quantile_calibration": q95,
        "adaptive_response": adaptive,
        "bootstrap_prior": bootstrap_prior,
        "spatial_agreement": agreement,
        "I_AUROC": round(float(source["I_AUROC"]), 1),
        "AUPRO": round(float(source["AUPRO"]), 1),
        "P_AUROC": round(float(source["P_AUROC"]), 1),
    })
write_csv(out_root / "component_ablation_mvtec3d.csv", table_rows, ["dataset_key", "dataset", "variant_label", "variant", "E_c", "E_m", "E_hat_m", "quantile_calibration", "adaptive_response", "bootstrap_prior", "spatial_agreement", "I_AUROC", "AUPRO", "P_AUROC"])
print(f"WROTE {out_root / 'occn_variant_mean.csv'}")
print(f"WROTE {out_root / 'component_ablation_mvtec3d.csv'}")
PY
