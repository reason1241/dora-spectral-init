"""Plot GSM8K development accuracy and MetaMathQA development loss."""

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from plot_condition_accuracy import (
    CONDITION_COLORS,
    CONDITION_GROUPS,
    CONFIRMATION_SEEDS,
    FIGURES,
    RESULTS,
)

MEASUREMENTS = RESULTS / "metamathqa" / "analysis" / "measurements.csv"
OUTPUT = FIGURES / "05-convergence.png"
CONDITIONS = tuple(condition for group in CONDITION_GROUPS.values() for condition in group)


def summarize_trajectory(measurements, *, dataset, metric, example_count):
    """Summarize six seed measurements at each step on a fixed subset."""
    rows = measurements[
        (measurements["measurement"] == dataset) & (measurements["metric"] == metric)
    ]
    if rows.empty or not rows["count"].eq(example_count).all():
        raise ValueError(f"Expected {example_count} development examples for {dataset}")
    if rows["example_ids_json"].nunique() != 1:
        raise ValueError(f"Development examples changed across steps or conditions for {dataset}")

    expected_runs = pd.MultiIndex.from_product(
        [CONDITIONS, sorted(rows["step"].unique()), CONFIRMATION_SEEDS],
        names=["condition", "step", "seed"],
    )
    actual_runs = pd.MultiIndex.from_frame(rows[["condition", "step", "seed"]])
    if actual_runs.has_duplicates or set(actual_runs) != set(expected_runs):
        raise ValueError(f"Expected every condition and six seeds at each step for {dataset}")

    return rows.groupby(["condition", "step"])["value"].agg(mean="mean", sd="std")


def plot_trajectory(axis, summary, *, title, ylabel):
    for condition in CONDITIONS:
        condition_summary = summary.loc[condition]
        steps = condition_summary.index
        average = condition_summary["mean"]
        seed_sd = condition_summary["sd"]
        color = CONDITION_COLORS[condition]
        axis.plot(steps, average, color=color, marker="o", markersize=3, label=condition)
        axis.fill_between(steps, average - seed_sd, average + seed_sd, color=color, alpha=0.12)

    axis.set(title=title, ylabel=ylabel, xticks=[0, 1000, 3125, 6250, 9375])
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.set_axisbelow(True)
    axis.grid(alpha=0.35)


def main():
    measurements = pd.read_csv(MEASUREMENTS)
    gsm8k_accuracy = summarize_trajectory(
        measurements, dataset="gsm8k-development-subset", metric="accuracy", example_count=128,
    )
    metamathqa_loss = summarize_trajectory(
        measurements, dataset="metamathqa-development", metric="answer_nll", example_count=500,
    )

    plt.style.use("default")
    figure, (accuracy_axis, loss_axis) = plt.subplots(ncols=2, sharex=True, figsize=(9.5, 3.5))
    figure.subplots_adjust(left=0.085, right=0.98, top=0.76, bottom=0.20, wspace=0.27)
    plot_trajectory(
        accuracy_axis, gsm8k_accuracy, title="GSM8K development accuracy", ylabel="Accuracy (%)",
    )
    plot_trajectory(
        loss_axis, metamathqa_loss,
        title="MetaMathQA development loss", ylabel="Nats per answer token",
    )
    handles, labels = accuracy_axis.get_legend_handles_labels()
    figure.legend(handles, labels, title="Mean ± 1 SD", loc="upper center", ncols=8)
    figure.supxlabel("Optimizer steps", y=0.045)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=240, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
