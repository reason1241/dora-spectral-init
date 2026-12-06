"""Plot GSM8K test accuracy for the six seeds in each MetaMathQA condition."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


REPORTS = Path(__file__).resolve().parents[1] / "reports" / "team"
SEED_RESULTS = REPORTS / "metamathqa-v4" / "analysis" / "seed-results.csv"
OUTPUT = REPORTS / "metamathqa-evaluation" / "00-condition-accuracy.png"

CONDITION_GROUPS = {
    "Baselines": ("L0", "D0"),
    "LoRA": ("A-S", "A-R"),
    "Detached DoRA": ("D-S", "D-R"),
    "Attached DoRA": ("E-S", "E-R"),
}
BASELINE_LABELS = {"L0": "L0 (LoRA)", "D0": "D0 (DoRA)"}
CONDITION_COLORS = {
    "L0": "tab:gray",
    "D0": "tab:cyan",
    "A-S": "tab:blue",
    "A-R": "tab:orange",
    "D-S": "tab:purple",
    "D-R": "tab:green",
    "E-S": "tab:pink",
    "E-R": "tab:brown",
}
CONFIRMATION_SEEDS = (101, 202, 303, 404, 505, 606)
# Small vertical offsets keep dots with the same accuracy visible.
SEED_DOT_OFFSETS = (-0.17, -0.10, -0.03, 0.03, 0.10, 0.17)
GROUP_SPACING = 2.4


def load_condition_accuracies(csv_path):
    accuracy_by_seed = defaultdict(dict)
    with csv_path.open(newline="", encoding="utf-8") as source:
        for record in csv.DictReader(source):
            condition = record["condition"]
            seed = int(record["seed"])
            if seed in accuracy_by_seed[condition]:
                raise ValueError(f"Duplicate test result for {condition}, seed {seed}")
            accuracy_by_seed[condition][seed] = float(record["accuracy"])

    condition_accuracies = {}
    expected_seeds = set(CONFIRMATION_SEEDS)
    for conditions in CONDITION_GROUPS.values():
        for condition in conditions:
            seed_results = accuracy_by_seed[condition]
            if seed_results.keys() != expected_seeds:
                raise ValueError(f"Expected six paired test seeds for {condition}")
            condition_accuracies[condition] = [seed_results[seed] for seed in CONFIRMATION_SEEDS]
    return condition_accuracies


def plot_condition_accuracies(condition_accuracies):
    plt.style.use("default")
    figure, axis = plt.subplots(figsize=(9, 4.5))
    figure.subplots_adjust(left=0.24, right=0.89, top=0.87)
    axis.axhspan(-0.5, 1.5, color="0.93", zorder=0)
    row_label_transform = axis.get_yaxis_transform()
    row_positions = []
    condition_labels = []

    for group_index, (group_name, conditions) in enumerate(CONDITION_GROUPS.items()):
        first_row = group_index * GROUP_SPACING
        axis.text(
            -0.33,
            first_row + 0.5,
            group_name,
            transform=row_label_transform,
            va="center",
            weight="bold" if group_name == "Baselines" else "normal",
        )

        for condition_index, condition in enumerate(conditions):
            row_position = first_row + condition_index
            seed_accuracies = condition_accuracies[condition]
            mean_accuracy = mean(seed_accuracies)
            seed_sd = stdev(seed_accuracies)
            condition_color = CONDITION_COLORS[condition]
            seed_dot_positions = [row_position + offset for offset in SEED_DOT_OFFSETS]

            row_positions.append(row_position)
            condition_labels.append(BASELINE_LABELS.get(condition, condition))
            axis.errorbar(
                mean_accuracy,
                row_position,
                xerr=seed_sd,
                fmt="D",
                color=condition_color,
                capsize=4,
                markersize=6,
                markeredgecolor="white",
                zorder=2,
            )
            axis.scatter(seed_accuracies, seed_dot_positions, color=condition_color, s=20, zorder=3)
            axis.text(
                1.025,
                row_position,
                f"{mean_accuracy:.2f}",
                transform=row_label_transform,
                va="center",
            )

    axis.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color="black", label="Seed"),
            Line2D([], [], marker="D", color="black", label="Mean ± 1 SD"),
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncols=2,
    )
    axis.text(1.025, 1.025, "Mean", transform=axis.transAxes)
    axis.set(
        yticks=row_positions,
        yticklabels=condition_labels,
        ylim=(row_positions[-1] + 0.55, -0.55),
    )
    axis.set_xlabel("GSM8K test accuracy (%)")
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=0.5)
    return figure


def main():
    condition_accuracies = load_condition_accuracies(SEED_RESULTS)
    figure = plot_condition_accuracies(condition_accuracies)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=240, facecolor="white")
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
