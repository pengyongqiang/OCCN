import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

METRICS = ["I-AUROC", "AUPRO", "P-AUROC"]
RATES = [30, 50, 70]


def load_mean(name):
    path = RESULTS / name / "occn_results.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["mean"]


def compact(mean):
    if mean is None:
        return None
    return {
        condition: {metric: values[metric] for metric in METRICS}
        for condition, values in mean.items()
    }


def aggregate_seed_runs():
    out = {}
    seed_names = {42: "10cls_r{rate}_rgbfg_imageonly_both", 7: "seed7_r{rate}_rgbfg_imageonly_both", 123: "seed123_r{rate}_rgbfg_imageonly_both"}
    for rate in RATES:
        loaded = []
        for seed, template in seed_names.items():
            mean = load_mean(template.format(rate=rate))
            if mean is not None:
                loaded.append((seed, mean))
        if not loaded:
            continue
        conditions = sorted(loaded[0][1].keys())
        out[str(rate)] = {"seeds": [seed for seed, _ in loaded], "conditions": {}}
        for condition in conditions:
            out[str(rate)]["conditions"][condition] = {}
            for metric in METRICS:
                values = [mean[condition][metric] for _, mean in loaded]
                avg = sum(values) / len(values)
                if len(values) > 1:
                    var = sum((v - avg) ** 2 for v in values) / (len(values) - 1)
                    std = var ** 0.5
                else:
                    std = 0.0
                out[str(rate)]["conditions"][condition][metric] = {
                    "mean": avg,
                    "std": std,
                    "values": values,
                }
    return out


def main():
    summary = {
        "main_seed42": {
            str(rate): compact(load_mean(f"10cls_r{rate}_rgbfg_imageonly_both"))
            for rate in RATES
        },
        "ablations_seed42": {
            str(rate): {
                "cycle_only": compact(load_mean(f"ablation_r{rate}_cycleonly")),
                "rgb_memory_no_foreground": compact(load_mean(f"ablation_r{rate}_rgbmem_nofg")),
                "rgb_memory_foreground_image": compact(load_mean(f"ablation_r{rate}_rgbmem_fg_imageonly")),
            }
            for rate in RATES
        },
        "seed_stability": aggregate_seed_runs(),
    }

    (RESULTS / "occn_experiment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = ["# OCCN Experiment Summary", ""]
    lines.append("## Main Results, Seed 42")
    for rate in RATES:
        lines.append("")
        lines.append(f"### Missing Rate {rate}%")
        mean = summary["main_seed42"][str(rate)]
        if mean is None:
            lines.append("missing")
            continue
        lines.append("| Condition | I-AUROC | AUPRO | P-AUROC |")
        lines.append("|---|---:|---:|---:|")
        for condition, values in mean.items():
            lines.append(
                f"| {condition} | {values['I-AUROC']:.4f} | {values['AUPRO']:.4f} | {values['P-AUROC']:.4f} |"
            )

    lines.append("")
    lines.append("## Ablations, Seed 42")
    for rate in RATES:
        lines.append("")
        lines.append(f"### Missing Rate {rate}%")
        lines.append("| Variant | Condition | I-AUROC | AUPRO | P-AUROC |")
        lines.append("|---|---|---:|---:|---:|")
        for variant, mean in summary["ablations_seed42"][str(rate)].items():
            if mean is None:
                lines.append(f"| {variant} | missing |  |  |  |")
                continue
            for condition, values in mean.items():
                lines.append(
                    f"| {variant} | {condition} | {values['I-AUROC']:.4f} | {values['AUPRO']:.4f} | {values['P-AUROC']:.4f} |"
                )

    lines.append("")
    lines.append("## Seed Stability")
    for rate, payload in summary["seed_stability"].items():
        lines.append("")
        lines.append(f"### Missing Rate {rate}%")
        lines.append(f"Seeds: {payload['seeds']}")
        lines.append("| Condition | Metric | Mean | Std |")
        lines.append("|---|---|---:|---:|")
        for condition, metrics in payload["conditions"].items():
            for metric, values in metrics.items():
                lines.append(f"| {condition} | {metric} | {values['mean']:.4f} | {values['std']:.4f} |")

    (RESULTS / "occn_experiment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("WROTE", RESULTS / "occn_experiment_summary.json")
    print("WROTE", RESULTS / "occn_experiment_summary.md")


if __name__ == "__main__":
    main()
