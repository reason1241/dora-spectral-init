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


def spectral_gains(accuracies, method_code):
    # The loader returns each condition's scores in the same seed order.
    spectral_scores = accuracies[f"{method_code}-S"]
    random_scores = accuracies[f"{method_code}-R"]
    return [spectral - random for spectral, random in zip(spectral_scores, random_scores, strict=True)]


def save_hypothesis_figure(accuracies, *, title, comparison, reference, output):
    comparison_name, comparison_code = comparison
    reference_name, reference_code = reference
    comparison_gains = spectral_gains(accuracies, comparison_code)
    reference_gains = spectral_gains(accuracies, reference_code)
    seed_contrasts = [
        comparison_gain - reference_gain
        for comparison_gain, reference_gain in zip(comparison_gains, reference_gains, strict=True)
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
    contrast_axis.set_title(title, loc="left", pad=23)
    contrast_axis.text(
        0, 1.04,
        f"Spectral gains  {comparison_name} {mean(comparison_gains):+.2f} pp"
        f"  ·  {reference_name} {mean(reference_gains):+.2f} pp",
        transform=contrast_axis.transAxes,
    )
    contrast_axis.text(
        1, 1.04,
        f"Per seed  ({comparison_code}-S − {comparison_code}-R)"
        f" − ({reference_code}-S − {reference_code}-R)",
        transform=contrast_axis.transAxes, ha="right",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    print(output)


def main():
    save_hypothesis_figure(
        load_condition_accuracies(SEED_RESULTS),
        title="H1 · Detached DoRA vs. LoRA",
        comparison=("DoRA", "D"),
        reference=("LoRA", "A"),
        output=OUTPUT,
    )


if __name__ == "__main__":
    main()
