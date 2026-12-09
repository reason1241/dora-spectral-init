"""Plot the two hypothesis contrasts with the standard baseline gap for context."""

import csv
import os
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"
ANALYSIS = Path(os.environ.get("STUDY_DIR", RESULTS / "metamathqa")) / "analysis"
# Superseded by 01-h1-calculation.png and 02-h2-calculation.png; kept for its constants.
OUTPUT = Path(os.environ.get("FIGURES_DIR", RESULTS / "figures")) / "01-primary-result.png"
PRACTICAL_MARGIN_PP = 2  # Prespecified in docs/PROTOCOL.md.
CONFIRMATION_SEED_COUNT = 6
T_CRITICAL_95_DF_5 = 2.570581835636314  # Two-sided interval for six paired seeds.


@dataclass(frozen=True)
class Estimate:
    mean_pp: float
    lower_95_pp: float
    upper_95_pp: float


def load_contrasts():
    """Read the study's paired-seed estimates and confidence intervals."""
    with (ANALYSIS / "contrasts.csv").open(newline="", encoding="utf-8") as source:
        return {
            row["contrast"]: Estimate(
                float(row["mean_pp"]),
                float(row["lower_95_pp"]),
                float(row["upper_95_pp"]),
            )
            for row in csv.DictReader(source)
        }


def calculate_baseline_gap():
    """Pair standard DoRA and LoRA by seed before calculating the interval."""
    baseline_accuracy = {"D0": {}, "L0": {}}
    with (ANALYSIS / "seed-results.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            condition = row["condition"]
            if condition in baseline_accuracy:
                seed = int(row["seed"])
                if seed in baseline_accuracy[condition]:
                    raise ValueError(f"Duplicate baseline result for {condition}, seed {seed}")
                baseline_accuracy[condition][seed] = float(row["accuracy"])

    dora = baseline_accuracy["D0"]
    lora = baseline_accuracy["L0"]
    if dora.keys() != lora.keys() or len(dora) != CONFIRMATION_SEED_COUNT:
        raise ValueError("Expected six paired baseline seeds")

    paired_differences = [dora[seed] - lora[seed] for seed in sorted(dora)]
    mean_gap = mean(paired_differences)
    half_width = T_CRITICAL_95_DF_5 * stdev(paired_differences) / sqrt(len(paired_differences))
    return Estimate(mean_gap, mean_gap - half_width, mean_gap + half_width)


def draw_estimates(axis, rows):
    row_labels = []
    for position, (label, estimate, color) in enumerate(rows):
        error_below = estimate.mean_pp - estimate.lower_95_pp
        error_above = estimate.upper_95_pp - estimate.mean_pp
        axis.errorbar(
            estimate.mean_pp,
            position,
            xerr=[[error_below], [error_above]],
            fmt="o",
            color=color,
            capsize=4,
        )
        summary = (
            f"{estimate.mean_pp:+.2f} "
            f"[{estimate.lower_95_pp:+.2f}, {estimate.upper_95_pp:+.2f}]"
        ).replace("-", "−")
        axis.text(1.025, position, summary, transform=axis.get_yaxis_transform(), va="center")
        row_labels.append(label)

    axis.set(yticks=range(len(rows)), yticklabels=row_labels, ylim=(len(rows) - 0.5, -0.5))


def main():
    contrasts = load_contrasts()
    baseline_gap = calculate_baseline_gap()
    lora_gain = contrasts["delta_A"].mean_pp
    detached_gain = contrasts["delta_D"].mean_pp
    attached_gain = contrasts["delta_E"].mean_pp
    hypothesis_rows = [
        (
            "H1 · Detached DoRA vs. LoRA\n"
            f"Spectral gains {detached_gain:+.2f} vs. {lora_gain:+.2f} pp",
            contrasts["J"],
            "tab:blue",
        ),
        (
            "H2 · Attached vs. detached DoRA\n"
            f"Spectral gains {attached_gain:+.2f} vs. {detached_gain:+.2f} pp",
            contrasts["I"],
            "tab:purple",
        ),
    ]

    plt.style.use("default")
    figure, axis = plt.subplots(figsize=(10.5, 3.3))
    figure.subplots_adjust(left=0.29, right=0.79, top=0.9, bottom=0.34)
    axis.axvline(0, color="0.5", linewidth=1, zorder=0)
    for margin in (-PRACTICAL_MARGIN_PP, PRACTICAL_MARGIN_PP):
        axis.axvline(margin, color="0.5", linestyle="--", linewidth=1, zorder=0)

    draw_estimates(axis, hypothesis_rows)
    axis.text(1.025, 1.04, "Mean [95% CI]", transform=axis.transAxes)
    axis.set(
        xlim=(-2.3, 2.3),
        xticks=[-PRACTICAL_MARGIN_PP, 0, PRACTICAL_MARGIN_PP],
        xticklabels=["−2\nPractical margin", "0\nNo change", "+2\nPractical margin"],
        xlabel="Change in spectral gain (pp)",
    )
    figure.text(
        0.29,
        0.065,
        f"Baseline accuracy gap (D0 − L0)  {baseline_gap.mean_pp:+.2f} pp "
        f"[{baseline_gap.lower_95_pp:+.2f}, {baseline_gap.upper_95_pp:+.2f}]",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
