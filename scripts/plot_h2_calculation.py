"""Show how attaching the DoRA norm changes the spectral gain."""

from plot_condition_accuracy import FIGURES, SEED_RESULTS, load_condition_accuracies
from plot_h1_calculation import save_hypothesis_figure

OUTPUT = FIGURES / "02-h2-calculation.png"


def main():
    save_hypothesis_figure(
        load_condition_accuracies(SEED_RESULTS),
        title="H2 · Attached vs. detached DoRA",
        comparison=("Attached", "E"),
        reference=("Detached", "D"),
        output=OUTPUT,
    )


if __name__ == "__main__":
    main()
