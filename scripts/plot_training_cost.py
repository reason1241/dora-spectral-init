"""Compare test accuracy and training cost across the eight MetaMathQA conditions."""

import argparse
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from dora_spectral.common.io import read_json
from dora_spectral.reporting.elapsed_time import read_elapsed_curve
from plot_condition_accuracy import (
    BASELINE_LABELS,
    CONDITION_COLORS,
    CONDITION_GROUPS,
    GROUP_SPACING,
    REPORTS,
    SEED_RESULTS,
    load_condition_accuracies,
)


OUTPUT = REPORTS / "metamathqa-evaluation" / "03-training-cost.png"
# The four uninterrupted H100 runs used for each condition in the timing analysis.
TIMING_RUNS = {
    "L0": ("mchoi345/metamathqa-baselines-mb8-h100", (101, 202, 404, 606)),
    "D0": ("mchoi345/metamathqa-baselines-mb8-h100", (101, 202, 303, 606)),
    "A-S": ("ssamudrala34/metamathqa-suraj-as-ar", (202, 303, 505, 606)),
    "A-R": ("ssamudrala34/metamathqa-suraj-as-ar", (202, 303, 505, 606)),
    "D-S": ("bshook9/metamathqa-v4", (202, 303, 404, 606)),
    "D-R": ("bshook9/metamathqa-v4", (101, 202, 404, 606)),
    "E-S": ("mchoi345/metamathqa-es-er-mb8", (101, 303, 505, 606)),
    "E-R": ("mchoi345/metamathqa-es-er-mb8", (101, 202, 404, 606)),
}
BASELINE_SHADE = "0.93"


def load_training_costs():
    minutes = {condition: [] for condition in TIMING_RUNS}
    memory_gib = {condition: [] for condition in TIMING_RUNS}

    for condition, (export_directory, seeds) in TIMING_RUNS.items():
        training_export = REPORTS.parent / export_directory
        horizon = read_json(training_export / "settings.json")["horizon"]
        for seed in seeds:
            run = training_export / "confirmation" / f"{condition}-s{seed}"
            _, elapsed_hours, device = read_elapsed_curve(run / "trainer_state.json", horizon)
            if device != "NVIDIA H100 80GB HBM3":
                raise ValueError(f"Expected an H100 timing run, found {device!r} in {run}")
            minutes[condition].append(60 * elapsed_hours[-1])
            summary = read_json(run / "training-summary.json")
            memory_gib[condition].append(summary["peak_allocated_bytes"] / 1024**3)

    return minutes, memory_gib


def plot_comparison(
    axis, condition_positions, samples_by_condition, summarize, *, title, limits, decimals, vertical,
):
    for condition, position in condition_positions.items():
        samples = samples_by_condition[condition]
        summary = summarize(samples)
        color = CONDITION_COLORS[condition]
        center = (len(samples) - 1) / 2
        seed_positions = [position + 0.10 * (index - center) for index in range(len(samples))]

        if vertical:
            run_x, run_y = seed_positions, samples
            summary_x, summary_y = position, summary
            axis.text(
                position, 1.035, f"{summary:.{decimals}f}",
                transform=axis.get_xaxis_transform(), ha="center",
            )
        else:
            run_x, run_y = samples, seed_positions
            summary_x, summary_y = summary, position
            axis.text(
                1.035, position, f"{summary:.{decimals}f}",
                transform=axis.get_yaxis_transform(), va="center",
            )

        axis.scatter(run_x, run_y, color=color, s=23, alpha=0.55, zorder=2)
        axis.scatter(
            summary_x, summary_y, marker="D", color=color, s=65,
            edgecolors="black", linewidths=1.4, zorder=3,
        )

    axis.set_axisbelow(True)
    if vertical:
        axis.set(ylim=limits)
        axis.set_title(title, pad=23)
        axis.axvspan(-0.5, 1.5, color=BASELINE_SHADE, zorder=0)
        axis.grid(axis="y", alpha=0.4)
    else:
        axis.set(title=title, xlim=limits)
        axis.axhspan(-0.5, 1.5, color=BASELINE_SHADE, zorder=0)
        axis.grid(axis="x", alpha=0.4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vertical", action="store_true", help="Stack three plots with conditions on x.")
    args = parser.parse_args()

    accuracies = load_condition_accuracies(SEED_RESULTS)
    minutes, memory_gib = load_training_costs()
    condition_positions = {
        condition: group_index * GROUP_SPACING + condition_index
        for group_index, conditions in enumerate(CONDITION_GROUPS.values())
        for condition_index, condition in enumerate(conditions)
    }
    condition_labels = [BASELINE_LABELS.get(condition, condition) for condition in condition_positions]
    condition_limits = (-0.5, max(condition_positions.values()) + 0.5)

    plt.style.use("default")
    if args.vertical:
        figure, (accuracy_axis, time_axis, memory_axis) = plt.subplots(
            nrows=3, sharex=True, figsize=(9.5, 6.5),
        )
        figure.subplots_adjust(left=0.07, right=0.98, top=0.85, bottom=0.12, hspace=0.66)
        memory_axis.set(
            xticks=list(condition_positions.values()),
            xticklabels=condition_labels,
            xlim=condition_limits,
        )
    else:
        figure, (accuracy_axis, time_axis, memory_axis) = plt.subplots(
            ncols=3, sharey=True, figsize=(11, 4.6),
        )
        figure.subplots_adjust(left=0.12, right=0.91, top=0.80, bottom=0.16, wspace=0.55)
        accuracy_axis.set(
            yticks=list(condition_positions.values()),
            yticklabels=condition_labels,
            ylim=condition_limits[::-1],
        )
        time_axis.tick_params(axis="y", left=False)
        memory_axis.tick_params(axis="y", left=False)

    plot_comparison(
        accuracy_axis, condition_positions, accuracies, mean,
        title="GSM8K test accuracy (%)", limits=(68.1, 71.2), decimals=2, vertical=args.vertical,
    )
    plot_comparison(
        time_axis, condition_positions, minutes, mean,
        title="Training time (min)", limits=(0, 125), decimals=1, vertical=args.vertical,
    )
    plot_comparison(
        memory_axis, condition_positions, memory_gib, median,
        title="Peak GPU memory (GiB)", limits=(0, 48), decimals=1, vertical=args.vertical,
    )

    figure.legend(
        handles=[
            Line2D([], [], color="black", marker="o", linestyle="none", label="Run"),
            Line2D(
                [], [], marker="D", linestyle="none", markerfacecolor="white",
                markeredgecolor="black", markeredgewidth=1.4,
                label="Mean (accuracy, time) or median (memory)",
            ),
            Patch(facecolor=BASELINE_SHADE, label="Baselines"),
        ],
        loc="upper center", ncols=3,
    )
    if not args.vertical:
        figure.text(
            0.5, 0.055,
            "Accuracy uses six seeds. Cost uses four uninterrupted H100 runs per condition. "
            "Time excludes development generation.",
            ha="center",
        )
    output = OUTPUT.with_stem(f"{OUTPUT.stem}-vertical") if args.vertical else OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
