"""Read recorded measurements without inventing missing historical checkpoints."""

import json

import numpy as np

from dora_spectral.common.io import read_json
from dora_spectral.common.schedules import tracking_settings


def learning_curve_rows(directory, manifest, selected):
    rows = []
    for condition in manifest["conditions"]:
        winner = selected["winners"][condition]
        for seed in manifest["confirmation_seeds"]:
            root = directory / f"confirmation/{condition}-s{seed}"
            logs = {
                row["step"]: row
                for row in (
                    json.loads(line) for line in (root / "training.jsonl").read_text().splitlines()
                )
            }
            measurements = []
            tracked = root / "tracking"
            tracking = manifest["config"].get("tracking")
            if tracking:
                schedule = tracking_settings(
                    manifest["config"],
                    manifest["horizon"],
                    manifest["epoch_steps"],
                    len(manifest["development_ids"]),
                )
                for name, metric in (("accuracy", "accuracy"), ("loss", "answer_nll")):
                    for step in schedule[name]["steps"]:
                        path = tracked / f"step-{step}/{name}.json"
                        if not path.exists():
                            raise ValueError(f"missing scheduled measurement: {path}")
                        record = read_json(path)
                        if record["step"] != step or record["count"] != schedule[name]["examples"]:
                            raise ValueError(f"tracking step or denominator differs: {path}")
                        measurements.append((metric, record))
            if not tracking or not schedule["accuracy"]["steps"]:
                # Use the first 128 examples for comparable epoch accuracy curves.
                for path in root.glob("development-step-*/metrics.json"):
                    step = int(path.parent.name.rsplit("-", 1)[1])
                    metrics = read_json(path)
                    predictions = read_json(path.parent / "predictions.json")[:128]
                    common = {
                        "step": step,
                        "training_seconds": logs[step].get(
                            "training_seconds", logs[step]["elapsed_seconds"]
                        ),
                        "training_elapsed_seconds": logs[step]["elapsed_seconds"],
                        "cumulative_examples": logs[step].get("cumulative_examples"),
                        "cumulative_supervised_tokens": logs[step].get(
                            "cumulative_supervised_tokens"
                        ),
                        "evaluation_seconds": None,
                        "timing_definition": "training"
                        if "training_seconds" in logs[step]
                        else "legacy loop elapsed time, including diagnostics/checkpoint IO",
                    }
                    measurements.append(
                        (
                            "accuracy",
                            {
                                **common,
                                "count": len(predictions),
                                "example_ids": [row["id"] for row in predictions],
                                "accuracy": 100
                                * sum(row["correct"] for row in predictions)
                                / len(predictions),
                                "truncation_rate": sum(row["truncated"] for row in predictions)
                                / len(predictions),
                                "parse_failure_rate": None,
                            },
                        )
                    )
                    if not tracking or step not in schedule["loss"]["steps"]:
                        measurements.append(
                            (
                                "answer_nll",
                                {
                                    **common,
                                    "count": len(manifest["development_ids"]),
                                    "example_ids": manifest["development_ids"],
                                    "answer_nll": metrics["answer_nll"],
                                },
                            )
                        )
            for metric, record in measurements:
                expected_ids = manifest["development_ids"][: record["count"]]
                if record["example_ids"] != expected_ids:
                    raise ValueError("learning curve does not use the fixed development subset")
                rows.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "rank": manifest["config"]["rank"],
                        "gamma": winner["gamma"],
                        "learning_rate": winner["learning_rate"],
                        "metric": metric,
                        "value": record[metric],
                        "step": record["step"],
                        "count": record["count"],
                        "example_ids_json": json.dumps(expected_ids),
                        "training_seconds": record["training_seconds"],
                        "training_elapsed_seconds": record["training_elapsed_seconds"],
                        "evaluation_seconds": record["evaluation_seconds"],
                        "cumulative_examples": record["cumulative_examples"],
                        "cumulative_supervised_tokens": record["cumulative_supervised_tokens"],
                        "truncation_rate": record.get("truncation_rate"),
                        "parse_failure_rate": record.get("parse_failure_rate"),
                        "timing_definition": record["timing_definition"],
                    }
                )
    return sorted(rows, key=lambda row: (row["condition"], row["seed"], row["metric"], row["step"]))


def plot_learning_curves(rows, output, comparison, metrics=("accuracy", "answer_nll")):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes_to_plot = {"steps": "step", "training-seconds": "training_seconds"}
    if rows and all(row["cumulative_supervised_tokens"] is not None for row in rows):
        axes_to_plot["tokens"] = "cumulative_supervised_tokens"
    for filename, horizontal in axes_to_plot.items():
        figure, array = plt.subplots(
            1, len(metrics), figsize=(6 * len(metrics), 4), constrained_layout=True, squeeze=False
        )
        axes = list(array.flat)
        for axis, metric in zip(axes, metrics, strict=True):
            colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
            for index, condition in enumerate(sorted({row["condition"] for row in rows})):
                values = [r for r in rows if r["condition"] == condition and r["metric"] == metric]
                if not values:
                    continue
                signatures = {r["example_ids_json"] for r in values}
                if len(signatures) != 1:
                    raise ValueError("cannot combine curves with different evaluation subsets")
                first = values[0]
                gamma = f"{first['gamma']:g}" if condition not in {"L0", "D0"} else "unused"
                seed_curve(
                    axis,
                    values,
                    horizontal,
                    "value",
                    color=colors[index % len(colors)],
                    label=f"{condition}, γ={gamma}, LR={first['learning_rate']:g}",
                    markersize=3,
                )
            label = {
                "step": "Optimizer steps",
                "training_seconds": "Recorded training seconds",
                "cumulative_supervised_tokens": "Supervised tokens processed",
            }[horizontal]
            axis.set(
                xlabel=label,
                ylabel="Development accuracy (%)"
                if metric == "accuracy"
                else "Development answer NLL",
            )
        axes[-1].legend(fontsize=6, ncol=2)
        rank = rows[0]["rank"] if rows else "unknown"
        figure.suptitle(f"Rank {rank}; {comparison}. Thin lines: seeds; band: ±1 seed SD")
        figure.savefig(output / f"learning-curves-{filename}.png")
        plt.close(figure)


def seed_curve(axis, rows, horizontal, value, *, label, color=None, markersize=6):
    """Draw seed trajectories and mean ± SD at steps observed in every seed."""
    mean_label = label if color is not None else None
    if color is None:
        (line,) = axis.plot([], [], label=label)
        color = line.get_color()
    seeds = sorted({row["seed"] for row in rows})
    for seed in seeds:
        trajectory = sorted(
            (row for row in rows if row["seed"] == seed), key=lambda row: row["step"]
        )
        axis.plot(
            [row[horizontal] for row in trajectory],
            [row[value] for row in trajectory],
            color=color,
            alpha=0.2,
            linewidth=0.8,
        )
    common = set.intersection(
        *({row["step"] for row in rows if row["seed"] == seed} for seed in seeds)
    )
    grouped = [[row for row in rows if row["step"] == step] for step in sorted(common)]
    x = [np.mean([row[horizontal] for row in group]) for group in grouped]
    mean = np.array([np.mean([row[value] for row in group]) for group in grouped])
    sd = np.array(
        [
            np.std([row[value] for row in group], ddof=1) if len(group) > 1 else 0
            for group in grouped
        ]
    )
    axis.plot(x, mean, marker="o", markersize=markersize, color=color, label=mean_label)
    axis.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.12)
