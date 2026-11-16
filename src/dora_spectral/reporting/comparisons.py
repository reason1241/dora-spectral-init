"""Tables and figures shared by completed adapter comparisons."""

import json
from collections import defaultdict

import numpy as np

from dora_spectral.common.io import read_json, write_csv, write_json


def pyplot():
    """Use a file-only backend for reports on workstations and cluster nodes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def comparison_report(directory, output, conditions, table, contrasts, margin):
    """Write endpoint comparisons, paired intervals, runtime accounting, and diagnostics."""
    plt = pyplot()

    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    condition_rows = []
    failures = []
    stage_costs = defaultdict(float)
    attempts_recorded = 0
    for path in sorted(directory.rglob("invocations.jsonl")):
        relative = path.relative_to(directory)
        stage = "validation" if relative.parts[0].startswith("validation") else relative.parts[0]
        metadata = (
            read_json(path.parent / "run.json") if (path.parent / "run.json").exists() else {}
        )
        for attempt in jsonl(path):
            attempts_recorded += 1
            stage_costs[stage] += attempt["seconds"]
            if attempt["status"] in {"failed", "interrupted"}:
                failures.append(
                    {
                        "directory": path.parent.relative_to(directory).as_posix(),
                        "condition": metadata.get("condition"),
                        "seed": metadata.get("seed"),
                        "status": attempt["status"],
                        "seconds": attempt["seconds"],
                        "error_type": attempt.get("error", {}).get("type"),
                        "error": attempt.get("error", {}).get("message"),
                    }
                )
    for condition in conditions:
        runs = [row for row in table if row["condition"] == condition]
        condition_rows.append(
            {
                "condition": condition,
                "seeds": len(runs),
                "learning_rate": runs[0]["learning_rate"],
                "gamma": runs[0]["gamma"],
                "accuracy_mean": float(np.mean([row["accuracy"] for row in runs])),
                "accuracy_seed_sd": float(np.std([row["accuracy"] for row in runs], ddof=1)),
                "answer_nll_mean": float(np.mean([row["answer_nll"] for row in runs])),
                "training_seconds_mean": float(np.mean([row["training_seconds"] for row in runs])),
                "peak_reserved_GiB": max(row["peak_reserved_GiB"] for row in runs),
                "failed_invocations": sum(
                    row["condition"] == condition and row["status"] == "failed" for row in failures
                ),
                "interrupted_invocations": sum(
                    row["condition"] == condition and row["status"] == "interrupted"
                    for row in failures
                ),
            }
        )
    write_csv(output / "condition-results.csv", condition_rows)
    contrast_rows = []
    for name, row in contrasts.items():
        contrast_rows.append(
            {
                "contrast": name,
                "mean_pp": row["mean_pp"],
                "seed_sd_pp": row["seed_sd_pp"],
                "lower_95_pp": row["paired_seed_t_95_pp"][0],
                "upper_95_pp": row["paired_seed_t_95_pp"][1],
                "question_lower_95_pp": row["paired_question_bootstrap_95_pp"][0],
                "question_upper_95_pp": row["paired_question_bootstrap_95_pp"][1],
                "two_way_lower_95_pp": row["two_way_bootstrap_95_pp"][0],
                "two_way_upper_95_pp": row["two_way_bootstrap_95_pp"][1],
                "interpretation": row["interpretation"],
                "primary": row["primary"],
            }
        )
    write_csv(
        output / "contrasts.csv",
        contrast_rows,
        fields=[
            "contrast",
            "mean_pp",
            "seed_sd_pp",
            "lower_95_pp",
            "upper_95_pp",
            "question_lower_95_pp",
            "question_upper_95_pp",
            "two_way_lower_95_pp",
            "two_way_upper_95_pp",
            "interpretation",
            "primary",
        ],
    )
    write_csv(
        output / "failures.csv",
        failures,
        fields=["directory", "condition", "seed", "status", "seconds", "error_type", "error"],
    )
    write_csv(
        output / "cost-by-stage.csv",
        [
            {"stage": stage, "recorded_invocation_hours": seconds / 3600}
            for stage, seconds in sorted(stage_costs.items())
        ],
        fields=["stage", "recorded_invocation_hours"],
    )
    write_json(
        output / "runtime-accounting.json",
        {
            "recorded_invocations": attempts_recorded,
            "recorded_invocation_hours": sum(stage_costs.values()) / 3600
            if attempts_recorded
            else None,
            "by_stage_hours": {
                stage: seconds / 3600 for stage, seconds in sorted(stage_costs.items())
            },
            "allocated_gpu_hours": None,
            "scope": (
                "Recorded attempts include interruptions and failures. Allocation idle time "
                "and unrecorded kills are unknown. Component timings are partial and do not "
                "sum to invocation wall time."
            ),
        },
    )
    components = defaultdict(float)
    # Each timing file is cumulative for one run; do not sum training summaries again.
    for filename, prefix in (
        ("training-timing.json", "training-loop"),
        ("evaluation-timing.json", "development"),
    ):
        for path in directory.rglob(filename):
            for name, seconds in read_json(path).items():
                components[f"{prefix}/{name}"] += seconds
    # MetaMathQA callbacks record per-measurement evaluation duration, including reused=0.
    for path in directory.glob("**/measurements/*/step-*/metrics.json"):
        components["development/evaluation"] += read_json(path)["evaluation_seconds"]
    for path in directory.glob("test/*/metrics.json"):
        metrics = read_json(path)
        components["official-test/generation"] += metrics["seconds"]
    write_csv(
        output / "cost-components.csv",
        [{"component": name, "seconds": seconds} for name, seconds in sorted(components.items())],
        fields=["component", "seconds"],
    )
    figure, axis = plt.subplots(figsize=(max(6, len(conditions)), 4), constrained_layout=True)
    axis.errorbar(
        range(len(conditions)),
        [row["accuracy_mean"] for row in condition_rows],
        yerr=[row["accuracy_seed_sd"] for row in condition_rows],
        fmt="o",
        capsize=4,
    )
    for index, condition in enumerate(conditions):
        values = [row["accuracy"] for row in table if row["condition"] == condition]
        axis.scatter([index] * len(values), values, alpha=0.4, s=15)
    base = read_json(directory / "test/BASE/metrics.json")
    axis.axhline(base["accuracy"], linestyle="--", color="gray", label="Base model")
    axis.set(
        xticks=range(len(conditions)),
        xticklabels=conditions,
        ylabel="GSM8K test accuracy (%)",
        title="Final accuracy; points: seeds; error bars: ±1 seed SD",
    )
    axis.legend()
    figure.savefig(figures / "final-accuracy.png")
    plt.close(figure)
    for filename, names in (
        ("primary-interaction", ("delta_A", "delta_D", "J")),
        ("secondary-interaction", ("delta_E", "delta_D", "I")),
    ):
        if not all(name in contrasts for name in names):
            continue
        figure, axis = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
        axis.axvspan(-margin, margin, color="gray", alpha=0.12, label=f"±{margin:g} pp margin")
        axis.axvline(0, color="gray", linewidth=0.8)
        for index, name in enumerate(names):
            row = contrasts[name]
            lower, upper = row["paired_seed_t_95_pp"]
            axis.errorbar(
                row["mean_pp"],
                index,
                xerr=[[row["mean_pp"] - lower], [upper - row["mean_pp"]]],
                fmt="o",
                capsize=4,
            )
        axis.set(
            yticks=range(len(names)),
            yticklabels=names,
            xlabel="Accuracy difference (percentage points)",
            title="Paired-seed 95% t intervals",
        )
        axis.legend(fontsize=8)
        figure.savefig(figures / f"{filename}.png")
        plt.close(figure)
    diagnostic_report(directory, output, table)


def diagnostic_report(directory, output, table):
    """Summarize recorded, committed diagnostic states using common layers within each run."""
    raw, summary, coverage = [], [], []
    metrics = (
        "relative_net_movement",
        "mean_row_angle_radians",
        "step_norm",
        "parallel_step_norm",
        "perpendicular_step_norm",
        "relative_magnitude_change",
        "magnitude_step_norm",
    )
    for run in table:
        condition, seed = run["condition"], run["seed"]
        root = directory / "confirmation" / f"{condition}-s{seed}"
        path = root / "diagnostics.jsonl"
        coverage.append({"condition": condition, "seed": seed, "recorded": path.exists()})
        if not path.exists():
            continue
        logs = {row["step"]: row for row in jsonl(root / "training.jsonl")}
        records = {row["step"]: row for row in jsonl(path)}
        records = {step: row for step, row in records.items() if step == 0 or step in logs}
        layers = (
            set.intersection(
                *({layer["layer"] for layer in row["layers"]} for row in records.values())
            )
            if records
            else set()
        )
        for step, record in sorted(records.items()):
            common = {
                "condition": condition,
                "seed": seed,
                "step": step,
                "training_seconds": logs[step]["training_seconds"] if step else 0,
            }
            for layer in record["layers"]:
                raw.append(
                    {**common, "layer": layer["layer"], "measurements_json": json.dumps(layer)}
                )
            selected = [layer for layer in record["layers"] if layer["layer"] in layers]
            row = {**common, "layer_count": len(layers)}
            for metric in metrics:
                values = [layer[metric] for layer in selected if metric in layer]
                if values:
                    row[metric] = float(np.mean(values))
            summary.append(row)
    write_csv(output / "diagnostics-coverage.csv", coverage)
    write_csv(
        output / "effective-weight-diagnostics.csv",
        raw,
        fields=["condition", "seed", "step", "training_seconds", "layer", "measurements_json"],
    )
    write_csv(
        output / "diagnostic-summary.csv",
        summary,
        fields=["condition", "seed", "step", "training_seconds", "layer_count", *metrics],
    )
    for filename, horizontal, fields in (
        ("effective-movement", "step", metrics[:2]),
        ("effective-movement-time", "training_seconds", metrics[:2]),
        ("update-norms", "step", metrics[2:5]),
        ("dora-magnitude", "step", metrics[5:]),
    ):
        trajectory_plot(summary, output / "figures" / f"{filename}.png", horizontal, fields)


def trajectory_plot(rows, path, horizontal, fields):
    """Plot observed per-seed trajectories and means where all recorded seeds align."""
    plt = pyplot()

    if not any(any(field in row for field in fields) for row in rows):
        return
    figure, axes = plt.subplots(
        1, len(fields), figsize=(6 * len(fields), 4), constrained_layout=True, squeeze=False
    )
    for axis, field in zip(axes.flat, fields, strict=True):
        for condition in sorted({row["condition"] for row in rows}):
            values = [row for row in rows if row["condition"] == condition and field in row]
            if not values:
                continue
            seeds = sorted({row["seed"] for row in values})
            (line,) = axis.plot([], [], label=condition)
            for seed in seeds:
                trajectory = sorted(
                    (row for row in values if row["seed"] == seed), key=lambda row: row["step"]
                )
                axis.plot(
                    [row[horizontal] for row in trajectory],
                    [row[field] for row in trajectory],
                    color=line.get_color(),
                    alpha=0.2,
                    linewidth=0.8,
                )
            common = set.intersection(
                *({row["step"] for row in values if row["seed"] == seed} for seed in seeds)
            )
            grouped = [[row for row in values if row["step"] == step] for step in sorted(common)]
            x = [np.mean([row[horizontal] for row in group]) for group in grouped]
            mean = np.array([np.mean([row[field] for row in group]) for group in grouped])
            sd = np.array(
                [
                    np.std([row[field] for row in group], ddof=1) if len(group) > 1 else 0
                    for group in grouped
                ]
            )
            axis.plot(x, mean, marker="o", color=line.get_color())
            axis.fill_between(x, mean - sd, mean + sd, color=line.get_color(), alpha=0.12)
        axis.set(
            xlabel="Optimizer steps" if horizontal == "step" else "Recorded training seconds",
            ylabel=field.replace("_", " "),
        )
    axes.flat[-1].legend(fontsize=7)
    figure.suptitle("Common recorded layers per run; thin lines: seeds; band: ±1 seed SD")
    figure.savefig(path)
    plt.close(figure)
