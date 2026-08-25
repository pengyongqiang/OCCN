from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ASSET_ROOT = Path(__file__).resolve().parents[1]
OCCN_ROOT = ASSET_ROOT.parents[1]
STABILITY_ROOT = OCCN_ROOT / "results" / "stability"
DEFAULT_OUTPUT = ASSET_ROOT / "figures" / "fig6_sensitivity.pdf"

METRICS = [
    ("I_AUROC", "I-AUROC", "#2468A2", "o"),
    ("AUPRO", "AUPRO", "#D55E00", "s"),
    ("P_AUROC", "P-AUROC", "#16825D", "^"),
]


def _load_groups() -> list[tuple[str, list[float], list[float], list[str], pd.DataFrame]]:
    memory = pd.read_csv(STABILITY_ROOT / "memory_sensitivity.csv")
    quantile = pd.read_csv(STABILITY_ROOT / "quantile_sensitivity.csv")
    topk = pd.read_csv(STABILITY_ROOT / "topk_sensitivity.csv")
    seed = pd.read_csv(STABILITY_ROOT / "seed_sensitivity_runs.csv")

    memory = memory[memory["dataset_key"] == "mvtec3d"].sort_values("memory_max_tokens")
    quantile = quantile[quantile["dataset_key"] == "mvtec3d"].sort_values("quantile_level")
    topk = topk[topk["dataset_key"] == "mvtec3d"].sort_values("topk_frac")
    seed = seed[seed["dataset_key"] == "mvtec3d"].sort_values("evaluation_seed")

    groups = [
        (
            "Tokens per class (K)",
            memory["memory_max_tokens"].astype(float).div(1000).tolist(),
            [5, 10, 20, 40],
            ["5", "10", "20", "40"],
            memory,
        ),
        (
            r"Quantile level $\tau$",
            quantile["quantile_level"].astype(float).tolist(),
            [0.80, 0.85, 0.90, 0.95, 0.99],
            ["0.80", "0.85", "0.90", "0.95", "0.99"],
            quantile,
        ),
        (
            r"Top-$k$ region (%)",
            topk["topk_frac"].astype(float).mul(100).tolist(),
            [0.5, 2, 5, 10],
            ["0.5", "2", "5", "10"],
            topk,
        ),
        (
            "Seed",
            seed["evaluation_seed"].astype(float).tolist(),
            [7, 21, 42, 84, 123],
            [str(int(value)) for value in seed["evaluation_seed"]],
            seed,
        ),
    ]
    for x_label, _, _, _, frame in groups:
        if frame.empty:
            raise ValueError(f"No stability records found for {x_label}")
    return groups


def draw_sensitivity_figure(output: Path) -> None:
    groups = _load_groups()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes_grid = plt.subplots(2, 2, figsize=(3.5, 2.62), sharey=True)
    axes = axes_grid.ravel()

    for ax, (x_label, x_values, x_ticks, x_labels, frame) in zip(axes, groups):
        for metric, label, color, marker in METRICS:
            ax.plot(
                x_values,
                frame[metric].astype(float).tolist(),
                color=color,
                marker=marker,
                markersize=2.5,
                markeredgewidth=0.5,
                linewidth=0.9,
                linestyle="-",
                label=label,
            )

        ax.set_xlabel(x_label, fontsize=5.8, labelpad=1)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(70, 100)
        ax.set_yticks([70, 80, 90, 100])
        ax.grid(True, color="#DEDEDE", linewidth=0.4)
        ax.tick_params(
            axis="both",
            direction="in",
            labelsize=5.3,
            length=1.8,
            width=0.55,
            pad=0.9,
        )
        ax.margins(x=0.05)

    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=3,
        fontsize=5.8,
        frameon=True,
        facecolor="white",
        edgecolor="#BEBEBE",
        framealpha=1.0,
        borderpad=0.24,
        handlelength=1.25,
        columnspacing=0.8,
        labelspacing=0.2,
    )
    legend.get_frame().set_linewidth(0.45)

    fig.subplots_adjust(
        left=0.085,
        right=0.995,
        top=0.90,
        bottom=0.12,
        wspace=0.12,
        hspace=0.42,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.018)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the OCCN stability figure.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    draw_sensitivity_figure(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
