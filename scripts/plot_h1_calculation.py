"""Show the paired-seed calculation behind H1."""

from math import sqrt
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from plot_condition_accuracy import (
    REPORTS,
    SEED_DOT_OFFSETS,
    SEED_RESULTS,
    load_condition_accuracies,
)
from plot_primary_result import PRACTICAL_MARGIN_PP, T_CRITICAL_95_DF_5


OUTPUT = REPORTS / "metamathqa-evaluation" / "01-h1-calculation.png"


def plot_paired_contrast(axis, seed_contrasts):
    mean_contrast = mean(seed_contrasts)
    standard_error = stdev(seed_contrasts) / sqrt(len(seed_contrasts))
    half_width = T_CRITICAL_95_DF_5 * standard_error

    axis.axvline(0, color="0.5", linewidth=1, zorder=0)
    axis.scatter(seed_contrasts, [1 + offset for offset in SEED_DOT_OFFSETS], color="tab:blue")
    axis.errorbar(mean_contrast, 0, xerr=half_width, fmt="D", color="tab:blue", capsize=4)
    axis.annotate(
        f"{mean_contrast:+.2f} pp", (mean_contrast, 0), xytext=(0, 11),
        textcoords="offset points", ha="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    axis.set(
        xlim=(-2.3, 2.3),
        xticks=[-PRACTICAL_MARGIN_PP, 0, PRACTICAL_MARGIN_PP],
        yticks=[0, 1],
        yticklabels=["Mean and interval", "Paired seeds"],
        ylim=(-0.5, 1.5),
    )


def main():
    accuracies = load_condition_accuracies(SEED_RESULTS)
    # The loader returns each condition's scores in the same seed order.
    lora_gains = [
        spectral - random
        for spectral, random in zip(accuracies["A-S"], accuracies["A-R"], strict=True)
    ]
    dora_gains = [
        spectral - random
        for spectral, random in zip(accuracies["D-S"], accuracies["D-R"], strict=True)
    ]
    seed_contrasts = [
        dora_gain - lora_gain
        for dora_gain, lora_gain in zip(dora_gains, lora_gains, strict=True)
    ]
    plt.style.use("default")
    figure, contrast_axis = plt.subplots(figsize=(9.5, 3.5))
    figure.subplots_adjust(left=0.16, right=0.93, top=0.80, bottom=0.24)
    plot_paired_contrast(contrast_axis, seed_contrasts)

    for margin in (-PRACTICAL_MARGIN_PP, PRACTICAL_MARGIN_PP):
        contrast_axis.axvline(margin, color="0.5", linestyle="--", linewidth=1, zorder=0)
    contrast_axis.set(
        xticklabels=["−2\nMargin", "0\nNo change", "+2\nMargin"],
        xlabel="Change in spectral gain (pp)",
    )
    contrast_axis.set_title("H1 · Detached DoRA vs. LoRA", loc="left", pad=23)
    contrast_axis.text(
        0, 1.04,
        f"Spectral gains  DoRA {mean(dora_gains):+.2f} pp  ·  LoRA {mean(lora_gains):+.2f} pp",
        transform=contrast_axis.transAxes,
    )
    contrast_axis.text(
        1, 1.04, "Per seed  (D-S − D-R) − (A-S − A-R)",
        transform=contrast_axis.transAxes, ha="right",
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=240, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
