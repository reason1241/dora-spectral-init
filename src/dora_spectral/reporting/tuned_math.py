"""Paired results and measured convergence for tuned MetaMathQA experiments."""

import hashlib
import json
from pathlib import Path

from dora_spectral.common.io import read_json, write_csv, write_json
from dora_spectral.common.provenance import record_provenance
from dora_spectral.reporting.comparisons import comparison_report, pyplot
from dora_spectral.reporting.curves import plot_learning_curves
from dora_spectral.reporting.results import finished, load_test_results
from dora_spectral.reporting.statistics import summarize_contrasts
from dora_spectral.tasks.gsm8k_answers import parse_answer


def selections(directory, plan):
    identity = hashlib.sha256((directory / "settings.json").read_bytes()).hexdigest()
    choices = {}
    for condition in plan["conditions"]:
        selected = read_json(directory / "tuning" / condition / "selection.json")
        if selected["condition"] != condition or selected["study_sha256"] != identity:
            raise ValueError("learning-rate selection belongs to another study/condition")
        choices[condition] = selected
    return choices


def measurement_rows(directory, plan, selected):
    """Load recorded confirmation measurements as dataset-labelled plot/table rows."""
    rows = []
    for condition in plan["conditions"]:
        for seed in plan["confirmation_seeds"]:
            root = directory / "confirmation" / f"{condition}-s{seed}"
            epoch = plan["epoch_steps"]
            points = sorted(
                {
                    0,
                    *range(plan["metric_interval"], plan["horizon"] + 1, plan["metric_interval"]),
                    *range(epoch, plan["horizon"] + 1, epoch),
                }
            )
            schedule = {
                "metamathqa-development": points,
                "gsm8k-development": range(0, plan["horizon"] + 1, epoch),
                "gsm8k-development-subset": plan.get("accuracy_steps", []),
                "metamathqa-development-full": [plan["horizon"]],
            }
            paths = [
                root / "measurements" / name / f"step-{step}" / "metrics.json"
                for name, steps in schedule.items()
                for step in steps
            ]
            for path in paths:
                if not path.exists():
                    raise ValueError(f"missing scheduled confirmation measurement: {path}")
                measurement = read_json(path)
                for metric in ("answer_nll", "accuracy"):
                    if metric not in measurement:
                        continue
                    rows.append(
                        {
                            **measurement,
                            "condition": condition,
                            "seed": seed,
                            "rank": plan["config"]["rank"],
                            "gamma": plan["gamma"],
                            "learning_rate": selected[condition]["learning_rate"],
                            "measurement": path.parents[1].name,
                            "metric": metric,
                            "value": measurement[metric],
                            "example_ids_json": json.dumps(measurement["example_ids"]),
                        }
                    )
    return sorted(
        rows,
        key=lambda row: (
            row["condition"],
            row["seed"],
            row["measurement"],
            row["metric"],
            row["step"],
        ),
    )


def convergence_rows(rows, ratios):
    """Report first observed loss-threshold crossings; leave unreached targets censored."""
    output = []
    keys = sorted({(row["condition"], row["seed"]) for row in rows})
    for condition, seed in keys:
        trajectory = [
            row
            for row in rows
            if row["condition"] == condition
            and row["seed"] == seed
            and row["measurement"] == "metamathqa-development"
            and row["metric"] == "answer_nll"
        ]
        if not trajectory or trajectory[0]["step"] != 0:
            raise ValueError("convergence requires a recorded step-0 MetaMathQA loss")
        if len({row["example_ids_json"] for row in trajectory}) != 1:
            raise ValueError("convergence measurements must use the same development examples")
        for ratio in ratios:
            threshold = trajectory[0]["value"] * ratio
            crossed = next((row for row in trajectory if row["value"] <= threshold), None)
            output.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "target_ratio": ratio,
                    "target_loss": threshold,
                    "reached": crossed is not None,
                    "first_observed_step": crossed["step"] if crossed else None,
                    "supervised_tokens": crossed["cumulative_supervised_tokens"]
                    if crossed
                    else None,
                    "training_seconds": crossed["training_seconds"] if crossed else None,
                    "last_observed_step": trajectory[-1]["step"],
                }
            )
    return output


def analyze(directory, plan, resamples=10000):
    """Read saved results, validate all pairs, and write statistics, curves, and convergence."""
    selected = selections(directory, plan)
    names = [
        "BASE",
        *[
            f"{condition}-s{seed}"
            for condition in plan["conditions"]
            for seed in plan["confirmation_seeds"]
        ],
    ]
    if not all(finished(directory / "test" / name) for name in names):
        raise ValueError("all planned test runs must finish before complete-study analysis")
    for condition in plan["conditions"]:
        selection_hash = hashlib.sha256(
            (directory / "tuning" / condition / "selection.json").read_bytes()
        ).hexdigest()
        for seed in plan["confirmation_seeds"]:
            root = directory / "test" / f"{condition}-s{seed}"
            if read_json(root / "run.json")["selected_lr_sha256"] != selection_hash:
                raise ValueError("test result uses a different selected learning rate")
    correct, table, _ = load_test_results(
        directory,
        plan,
        {"winners": selected},
        plan["conditions"],
        parse_answer=parse_answer,
        expected_ids=range(1319),
        identity_path=directory / "settings.json",
    )
    output = directory / "analysis"
    write_json(
        output / "statistics.json",
        {
            "contrasts": summarize_contrasts(
                correct,
                margin=plan["practical_margin_pp"],
                resamples=resamples,
                conditions=plan["conditions"],
                two_way=True,
            ),
            "conditions": plan["conditions"],
            "confirmation_seeds": plan["confirmation_seeds"],
            "rank": plan["config"]["rank"],
            "gamma": plan["gamma"],
            "datasets": plan["datasets"],
            "selected_learning_rates": {
                name: row["learning_rate"] for name, row in selected.items()
            },
            "boundary_winners": [name for name, row in selected.items() if row["boundary"]],
            "numerical_failures": {
                name: row["numerical_failures"] for name, row in selected.items()
            },
            "learning_rates_tested": plan["learning_rates"],
            "bootstrap_seed": 722,
            "bootstrap_resamples": resamples,
            "practical_margin_pp": plan["practical_margin_pp"],
            "test_count": 1319,
            "base_reference": read_json(directory / "test/BASE/metrics.json"),
            "interval_scope": (
                "Seed intervals condition on test questions and selected settings; "
                "item bootstrap conditions on trained models."
            ),
        },
    )
    rows = measurement_rows(directory, plan, selected)
    for name, metrics in (
        ("metamathqa-development", ("answer_nll",)),
        ("gsm8k-development", ("accuracy", "answer_nll")),
        ("gsm8k-development-subset", ("accuracy",)),
    ):
        subset = [row for row in rows if row["measurement"] == name]
        if not subset and name == "gsm8k-development-subset" and "accuracy_steps" not in plan:
            continue
        if not subset:
            raise ValueError(f"missing confirmation measurements: {name}")
        figures = output / "figures" / name
        figures.mkdir(parents=True, exist_ok=True)
        plot_learning_curves(subset, figures, "per-condition LR tuning; fixed γ=1", metrics=metrics)
    write_csv(output / "seed-results.csv", table)
    write_csv(
        output / "measurements.csv", rows, fields=sorted({key for row in rows for key in row})
    )
    convergence = convergence_rows(rows, plan["convergence_ratios"])
    write_csv(output / "convergence.csv", convergence)
    convergence_plot(convergence, output / "figures" / "convergence.png")
    search_report(directory, output, plan, selected)
    comparison_report(
        directory,
        output,
        plan["conditions"],
        table,
        read_json(output / "statistics.json")["contrasts"],
        plan["practical_margin_pp"],
    )
    record_provenance(output, Path(__file__), overwrite=True)
    print(f"Analysis: {output}")


def search_report(directory, output, plan, selected):
    """Report screening and promoted endpoints; absent failed trials are never scored as zero."""
    import math

    plt = pyplot()

    rows = []
    columns = min(4, len(plan["conditions"]))
    figure, axes = plt.subplots(
        math.ceil(len(plan["conditions"]) / columns),
        columns,
        figsize=(4 * columns, 3.5 * math.ceil(len(plan["conditions"]) / columns)),
        constrained_layout=True,
        squeeze=False,
    )
    for axis, condition in zip(axes.flat, plan["conditions"], strict=False):
        root = directory / "tuning" / condition
        promoted = read_json(root / "promotions.json")["learning_rates"]
        for stage, step, rates in (
            ("screen", plan["epoch_steps"], plan["learning_rates"]),
            ("finalist", plan["horizon"], promoted),
        ):
            points = []
            for lr in rates:
                candidate = root / f"lr-{lr:g}"
                path = (
                    candidate / "measurements/gsm8k-development" / f"step-{step}" / "metrics.json"
                )
                failure = candidate / "numerical-failure.json"
                if not path.exists() and not failure.exists():
                    raise ValueError(f"missing tuning outcome: {path}")
                metrics = read_json(path) if path.exists() else {}
                rows.append(
                    {
                        "condition": condition,
                        "learning_rate": lr,
                        "stage": stage,
                        "step": step,
                        "status": "complete" if metrics else "numerical_failure",
                        "accuracy": metrics.get("accuracy"),
                        "answer_nll": metrics.get("answer_nll"),
                        "selected": lr == selected[condition]["learning_rate"],
                        "promoted": lr in promoted,
                        "boundary_winner": selected[condition]["boundary"],
                        "failure": read_json(failure)["reason"] if failure.exists() else None,
                    }
                )
                if metrics:
                    points.append((lr, metrics["accuracy"]))
            if points:
                points.sort()
                axis.plot(
                    [row[0] for row in points], [row[1] for row in points], marker="o", label=stage
                )
        winner = selected[condition]
        endpoint = next(
            row for row in winner["finalists"] if row["learning_rate"] == winner["learning_rate"]
        )
        axis.scatter(
            [winner["learning_rate"]],
            [endpoint["accuracy"]],
            marker="*",
            s=140,
            color="black",
            label="Selected",
        )
        axis.set(
            xscale="log",
            xlabel="Learning rate",
            ylabel="GSM8K development accuracy (%)",
            title=condition,
            ylim=(0, 100),
        )
        axis.legend(fontsize=7)
        if winner["numerical_failures"]:
            axis.text(
                0.02,
                0.02,
                f"Numerical failures: {len(winner['numerical_failures'])}",
                transform=axis.transAxes,
                fontsize=7,
            )
    for axis in list(axes.flat)[len(plan["conditions"]) :]:
        axis.remove()
    figure.suptitle("LR search; fixed gamma\nScreen: epoch 1; finalists: epoch 3")
    figure.savefig(output / "figures/lr-search.png")
    plt.close(figure)
    write_csv(output / "lr-search.csv", rows)


def convergence_plot(rows, path):
    """Display observed threshold crossings and unreached runs without interpolating."""
    plt = pyplot()

    ratios = sorted({row["target_ratio"] for row in rows}, reverse=True)
    conditions = sorted({row["condition"] for row in rows})
    figure, axes = plt.subplots(
        1, len(ratios), figsize=(6 * len(ratios), 4), constrained_layout=True, squeeze=False
    )
    for axis, ratio in zip(axes.flat, ratios, strict=True):
        for index, condition in enumerate(conditions):
            subset = [
                row
                for row in rows
                if row["condition"] == condition and row["target_ratio"] == ratio
            ]
            for reached, marker in ((True, "o"), (False, "x")):
                values = [
                    row["first_observed_step"] if reached else row["last_observed_step"]
                    for row in subset
                    if row["reached"] == reached
                ]
                axis.scatter(
                    values,
                    [index] * len(values),
                    marker=marker,
                    label=("Reached" if reached else "Unreached at last observation")
                    if index == 0
                    else None,
                )
        axis.set(
            yticks=range(len(conditions)),
            yticklabels=conditions,
            xlabel="Optimizer steps",
            title=f"Loss target: {ratio:.0%} of initial loss",
        )
        axis.legend(fontsize=7)
    figure.suptitle("First observed MetaMathQA loss crossings; each point is a seed")
    figure.savefig(path)
    plt.close(figure)
