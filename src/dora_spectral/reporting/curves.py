"""Read the saved measurement plan and draw fixed-subset development trajectories."""

import json

from dora_spectral.common.io import read_json
from dora_spectral.reporting.results import validated_predictions


def measurement_rows(directory, plan, selected, *, parse_answer):
    """Return one tidy record per required condition, seed, measurement, step and metric."""
    import pandas as pd

    schedule = plan["measurement_plans"]["confirmation"]
    rows = []
    for condition in plan["conditions"]:
        for seed in plan["confirmation_seeds"]:
            root = directory / "confirmation" / f"{condition}-s{seed}"
            if read_json(root / "run.json")["measurement_plan"] != schedule:
                raise ValueError(f"confirmation measurement plan differs: {root}")
            for name, descriptor in schedule.items():
                for step in descriptor["steps"]:
                    count = descriptor.get("counts", {}).get(
                        str(step), len(descriptor["example_ids"])
                    )
                    ids = descriptor["example_ids"][:count]
                    path = root / "measurements" / name / f"step-{step}" / "metrics.json"
                    if not path.exists():
                        raise ValueError(f"missing scheduled confirmation measurement: {path}")
                    record = read_json(path)
                    if (
                        record["step"] != step
                        or record["example_ids"] != ids
                        or record["count"] != count
                        or record["dataset"] != descriptor["dataset"]
                    ):
                        raise ValueError(f"measurement step, dataset or subset differs: {path}")
                    if "accuracy" in descriptor["metrics"]:
                        predictions = validated_predictions(
                            path.parent / "predictions.json",
                            parse_answer=parse_answer,
                            expected_ids=ids,
                        )
                        accuracy = 100 * sum(row["correct"] for row in predictions) / count
                        if abs(record["accuracy"] - accuracy) > 1e-9:
                            raise ValueError(
                                f"measurement accuracy disagrees with predictions: {path}"
                            )
                    if "answer_nll" in descriptor["metrics"] and (
                        record["loss_unit"] != "nats_per_answer_token"
                        or record["supervised_tokens"] < 1
                    ):
                        raise ValueError(f"measurement loss unit differs: {path}")
                    for metric in descriptor["metrics"]:
                        rows.append(
                            {
                                "condition": condition,
                                "seed": seed,
                                "measurement": name,
                                "metric": metric,
                                "value": record[metric],
                                "step": step,
                                "count": count,
                                "example_ids_json": json.dumps(ids),
                                "cumulative_input_tokens": record["cumulative_input_tokens"],
                                "learning_rate": selected[condition]["learning_rate"],
                                "gamma": selected[condition]["gamma"],
                            }
                        )
    result = pd.DataFrame(rows)
    if (
        not result.empty
        and not result["value"]
        .map(lambda value: pd.notna(value) and abs(value) < float("inf"))
        .all()
    ):
        raise ValueError("nonfinite development measurement")
    return result.sort_values(["measurement", "metric", "condition", "seed", "step"])


def plot_learning_curves(frame, output):
    """Plot step/token curves only for streams with a consistent evaluation subset."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [
        (name, values)
        for name, values in frame.groupby(["measurement", "metric"], sort=True)
        if values["example_ids_json"].nunique() == 1 and values["step"].nunique() > 1
    ]
    for horizontal, label in (
        ("step", "Optimizer steps"),
        ("cumulative_input_tokens", "Non-padding input tokens processed"),
    ):
        if not groups:
            return
        figure, axes = plt.subplots(
            len(groups), 1, figsize=(8, 3 * len(groups)), squeeze=False, constrained_layout=True
        )
        for axis, ((measurement, metric), values) in zip(axes.flat, groups, strict=True):
            for condition, condition_rows in values.groupby("condition", sort=False):
                grouped = condition_rows.groupby("step").agg(
                    x=(horizontal, "mean"), mean=("value", "mean"), sd=("value", "std")
                )
                (line,) = axis.plot(grouped.x, grouped["mean"], marker="o", label=condition)
                axis.fill_between(
                    grouped.x,
                    grouped["mean"] - grouped.sd.fillna(0),
                    grouped["mean"] + grouped.sd.fillna(0),
                    color=line.get_color(),
                    alpha=0.15,
                )
            axis.set(xlabel=label, ylabel=metric, title=measurement)
        axes.flat[-1].legend(ncol=4, fontsize=8)
        figure.savefig(output / f"development-{horizontal}.png")
        plt.close(figure)
