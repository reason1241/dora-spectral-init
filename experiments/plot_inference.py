"""Plot base / unmerged / merged inference latency per condition from benchmark JSON files.

Reproduces the inference-cost figure from experiments.inference_cost outputs, e.g.
    .venv/bin/python -m experiments.plot_inference results/inference
Ratios above the orange bars are unmerged-adapter latency divided by base-model latency.
"""

import argparse
import json
from pathlib import Path

from dora_spectral.common.conditions import DEFAULT_CONDITIONS

MODES = (("base", "Base model"), ("unmerged", "Unmerged adapter"), ("merged", "Merged adapter"))
PHASES = (("prefill", "Prefill"), ("generation", "Generation"))


def load(directory):
    results = {}
    for path in sorted(Path(directory).glob("*.json")):
        record = json.loads(path.read_text())
        if {"condition", "base", "unmerged", "merged"} <= record.keys():
            results[record["condition"]] = record
    if not results:
        raise FileNotFoundError(f"no inference_cost JSON files in {directory}")
    return {c: results[c] for c in DEFAULT_CONDITIONS if c in results}


def table(results):
    lines = [
        f"{'condition':>9} {'phase':>10} {'base ms':>9} {'unmerged ms':>11} "
        f"{'merged ms':>9} {'unmerged/base':>13} {'merged/base':>11}"
    ]
    for condition, record in results.items():
        for phase, _ in PHASES:
            base, unmerged, merged = (record[m][phase]["median_ms"] for m, _ in MODES)
            lines.append(
                f"{condition:>9} {phase:>10} {base:9.2f} {unmerged:11.2f} {merged:9.2f} "
                f"{unmerged / base:12.2f}x {merged / base:10.2f}x"
            )
    return "\n".join(lines)


def plot(results, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    conditions = list(results)
    x, width = np.arange(len(conditions)), 0.25
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for axis, (phase, title) in zip(axes, PHASES, strict=True):
        tops = []
        for offset, (mode, label) in enumerate(MODES):
            values = [results[c][mode][phase]["median_ms"] for c in conditions]
            axis.bar(x + (offset - 1) * width, values, width * 0.92, label=label)
            tops.append(values)
        for i in range(len(conditions)):
            ratio = tops[1][i] / tops[0][i]
            axis.annotate(
                f"{ratio:.2f}×", (x[i], tops[1][i]), xytext=(0, 4),
                textcoords="offset points", ha="center", va="bottom", fontsize=8,
            )
        axis.set(title=title, xlabel="Condition", ylabel="Median latency (ms)")
        axis.set_xticks(x, conditions)
        axis.set_ylim(0, max(max(t) for t in tops) * 1.15)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=True)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, facecolor="white")
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results/inference"))
    parser.add_argument("--output", type=Path, help="PNG path (default: DIRECTORY/...png)")
    args = parser.parse_args(argv)
    results = load(args.directory)
    print(table(results))
    output = args.output or args.directory / "inference-latency.png"
    plot(results, output)
    print(f"Figure: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
