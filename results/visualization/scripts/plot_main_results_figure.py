from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt


ASSET_ROOT = Path(__file__).resolve().parents[1]
OCCN_ROOT = ASSET_ROOT.parents[1]
DEFAULT_TEX = OCCN_ROOT / "mypaper" / "paper" / "main.tex"
if ASSET_ROOT.name == "visualization" and ASSET_ROOT.parent.name == "results":
    DEFAULT_OUTPUT = ASSET_ROOT / "figures" / "fig3_main_results.pdf"
else:
    DEFAULT_OUTPUT = OCCN_ROOT / "mypaper" / "paper" / "figures" / "fig3_main_results.pdf"

METHODS = [
    "BTF",
    "M3DM",
    "Shape-G.",
    "+GMC",
    "+VLMo",
    "+Sha.",
    "+CMD.",
    "RADAR",
    "OCCN",
]
COLORS = {
    "BTF": "#111111",
    "M3DM": "#e69f00",
    "Shape-G.": "#0072b2",
    "+GMC": "#cc79a7",
    "+VLMo": "#d55e00",
    "+Sha.": "#009e73",
    "+CMD.": "#56b4e9",
    "RADAR": "#332288",
    "OCCN": "#d62728",
}
MARKERS = {
    "BTF": "v",
    "M3DM": "o",
    "Shape-G.": "s",
    "+GMC": "^",
    "+VLMo": "P",
    "+Sha.": "X",
    "+CMD.": "*",
    "RADAR": "D",
    "OCCN": "o",
}
RATES = [0, 30, 50, 70]
DATASETS = ["MVTec-3D AD", "Eyecandies"]
DATASET_OFFSETS = {"MVTec-3D AD": 0, "Eyecandies": 10}
SCENES = ["RGB miss", "3D miss", "both"]
SCENE_TITLES = {"RGB miss": "RGB miss", "3D miss": "3D miss", "both": "Both miss"}
SCENE_INDICES = {
    "RGB miss": [0, 1, 4, 7],
    "3D miss": [0, 2, 5, 8],
    "both": [0, 3, 6, 9],
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.1,
            "axes.titlesize": 5.4,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 5.0,
            "ytick.labelsize": 5.0,
            "legend.fontsize": 5.8,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _close_axis(ax: plt.Axes) -> None:
    ax.grid(True, color="#e6e6e6", lw=0.45)
    ax.tick_params(direction="in", length=1.8, width=0.6, pad=1.0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.65)
        spine.set_color("#444444")


def _read_main_table(tex_path: Path) -> dict[str, dict[str, list[float]]]:
    text = tex_path.read_text(encoding="utf-8")
    label = r"\label{tab:main_results}"
    start = text.find(label)
    if start < 0:
        raise ValueError(f"Cannot find {label} in {tex_path}")
    end = text.find(r"\end{table*}", start)
    if end < 0:
        raise ValueError(f"Cannot find the end of tab:main_results in {tex_path}")

    table: dict[str, dict[str, list[float]]] = {}
    metric: str | None = None
    metric_pattern = re.compile(r"rotatebox.*\{(I-AUROC|AUPRO|P-AUROC)\}")
    row_pattern = re.compile(r"^\s*&\s*([^&]+?)\s*&\s*(.*?)\\\\\s*$")

    for line in text[start:end].splitlines():
        metric_match = metric_pattern.search(line)
        if metric_match:
            metric = metric_match.group(1)
            table[metric] = {}

        row_match = row_pattern.match(line)
        if metric is None or row_match is None:
            continue
        method = row_match.group(1).strip()
        if method not in METHODS:
            continue
        values = [float(value) for value in re.findall(r"\d+(?:\.\d+)?", row_match.group(2))]
        if len(values) != 20:
            raise ValueError(
                f"Expected 20 values for {metric}/{method}, found {len(values)} in {tex_path}"
            )
        table[metric][method] = values

    expected_metrics = {"I-AUROC", "AUPRO", "P-AUROC"}
    if set(table) != expected_metrics:
        raise ValueError(f"Parsed metrics {sorted(table)}; expected {sorted(expected_metrics)}")
    for metric_name in expected_metrics:
        missing = [method for method in METHODS if method not in table[metric_name]]
        if missing:
            raise ValueError(f"Missing {metric_name} rows in {tex_path}: {', '.join(missing)}")
    return table


def _values(
    table: dict[str, dict[str, list[float]]],
    dataset: str,
    scene: str,
    metric: str,
    method: str,
) -> list[float]:
    offset = DATASET_OFFSETS[dataset]
    row = table[metric][method]
    return [row[offset + index] for index in SCENE_INDICES[scene]]


def draw_main_results_figure(tex_path: Path, output: Path) -> None:
    _setup_style()
    table = _read_main_table(tex_path)
    metrics = [
        ("I-AUROC", "I-AUROC (%)"),
        ("AUPRO", "AUPRO (%)"),
        ("P-AUROC", "P-AUROC (%)"),
    ]

    fig, axes = plt.subplots(
        3,
        6,
        figsize=(7.35, 2.52),
        sharex=True,
        gridspec_kw={"hspace": 0.12, "wspace": 0.00},
    )

    for col, (dataset, scene) in enumerate((d, s) for d in DATASETS for s in SCENES):
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            ax.set_box_aspect(0.50)
            for method in METHODS:
                is_occn = method == "OCCN"
                is_radar = method == "RADAR"
                is_btf = method == "BTF"
                ax.plot(
                    RATES,
                    _values(table, dataset, scene, metric, method),
                    color=COLORS[method],
                    marker=MARKERS[method],
                    linestyle="-",
                    lw=(
                        0.90
                        if is_occn
                        else (0.70 if is_radar else (0.62 if is_btf else 0.52))
                    ),
                    ms=1.95 if is_occn else 1.55,
                    mec=COLORS[method],
                    mew=0.48,
                    mfc=(
                        "white"
                        if method in {"M3DM", "Shape-G.", "RADAR", "OCCN"}
                        else COLORS[method]
                    ),
                    alpha=1.0 if (is_occn or is_radar or is_btf) else 0.88,
                    zorder=10 if is_occn else (8 if is_radar else 3),
                    label=method,
                )
            ax.set_xlim(-2, 72)
            ax.set_xticks(RATES)
            _close_axis(ax)
            if row == 0:
                ds_short = "MVTec" if dataset == "MVTec-3D AD" else "Eye."
                ax.set_title(
                    f"{ds_short}: {SCENE_TITLES[scene]}",
                    fontweight="bold",
                    pad=1.0,
                    fontsize=5.4,
                )
            if col == 0:
                ax.set_ylabel(ylabel, fontweight="bold", fontsize=5.4, labelpad=0.3)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelbottom=(row == len(metrics) - 1))
            ax.set_ylim(50, 100)
            ax.set_yticks([50, 75, 100])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(METHODS),
        bbox_to_anchor=(0.5, 0.058),
        frameon=False,
        handlelength=1.32,
        handletextpad=0.35,
        columnspacing=0.68,
    )

    fig.subplots_adjust(left=0.043, right=0.999, top=0.925, bottom=0.205)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.012)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw Fig. 3 from the latest tab:main_results values in main.tex."
    )
    parser.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    draw_main_results_figure(args.tex, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
