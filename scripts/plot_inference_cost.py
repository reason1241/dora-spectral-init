"""Plot 1.5B inference latency relative to the base model for each adapter."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from plot_condition_accuracy import CONDITION_GROUPS, REPORTS


INFERENCE = REPORTS / "inference"
OUTPUT = REPORTS / "metamathqa-evaluation" / "04-inference-cost.png"
CONDITIONS = tuple(condition for group in CONDITION_GROUPS.values() for condition in group)
PHASE_LABELS = {"prefill": "Prefill", "generation": "Generation"}
MODE_COLORS = {"unmerged": "tab:orange", "merged": "tab:blue"}
EXPECTED_WORKLOAD = {"batch_size": 1, "prompt_tokens": 256, "new_tokens": 32, "repeats": 20}


def load_latency_ratios():
    ratios = {phase: {mode: [] for mode in MODE_COLORS} for phase in PHASE_LABELS}
    for condition in CONDITIONS:
        report_path = INFERENCE / f"{condition}-s606.json"
        with report_path.open(encoding="utf-8") as source:
            report = json.load(source)

        if report["model"] != "Qwen/Qwen2.5-1.5B" or report["condition"] != condition:
            raise ValueError(f"Unexpected model or condition in {report_path}")
        if report["seed"] != 606 or report["device"] != "NVIDIA H100 80GB HBM3":
            raise ValueError(f"Unexpected seed or device in {report_path}")
        workload = report["workload"]
        if any(workload[key] != value for key, value in EXPECTED_WORKLOAD.items()):
            raise ValueError(f"Unexpected inference workload in {report_path}")

        for phase in PHASE_LABELS:
            base_latency = report["base"][phase]["median_ms"]
            for mode in MODE_COLORS:
                adapter_latency = report[mode][phase]["median_ms"]
                ratios[phase][mode].append(adapter_latency / base_latency)
    return ratios


def plot_latency(axis, ratios, title):
    positions = range(len(CONDITIONS))
    bar_width = 0.34
    for mode_index, (mode, color) in enumerate(MODE_COLORS.items()):
        offset = (mode_index - 0.5) * bar_width
        bars = axis.bar(
            [position + offset for position in positions],
            ratios[mode], width=bar_width, color=color, label=mode.capitalize(),
        )
        axis.bar_label(bars, fmt="%.2f×", padding=3, fontsize=8)

    axis.axhline(1, color="black", linestyle="--", linewidth=1, label="Unadapted base model (1×)")
    axis.set(title=title, xticks=positions, xticklabels=CONDITIONS, ylim=(0, 2.4))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.4)


def main():
    plt.style.use("default")
    figure, axes = plt.subplots(ncols=2, sharey=True, figsize=(9.5, 3.25))
    figure.subplots_adjust(left=0.11, right=0.98, top=0.76, bottom=0.14, wspace=0.13)

    ratios = load_latency_ratios()
    for axis, (phase, label) in zip(axes, PHASE_LABELS.items(), strict=True):
        plot_latency(axis, ratios[phase], label)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=3)
    figure.supylabel("Median latency relative to base model", x=0.015)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=240, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
