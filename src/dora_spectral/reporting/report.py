"""Focused paired-comparison reports from portable experiment evidence."""

import hashlib
import math

import pandas as pd

from dora_spectral.common.io import read_json, write_json
from dora_spectral.data.gsm8k_answers import parse_answer
from dora_spectral.reporting.curves import measurement_rows, plot_learning_curves
from dora_spectral.reporting.results import load_test_results
from dora_spectral.reporting.statistics import summarize_contrasts


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def selections(directory, plan):
    fixed_rates = plan.get("fixed_learning_rates")
    if fixed_rates is not None:
        return {
            condition: {"learning_rate": fixed_rates[condition], "gamma": plan["gamma"]}
            for condition in plan["conditions"]
        }
    if "learning_rates" not in plan:
        return {
            condition: {"learning_rate": plan["learning_rate"], "gamma": plan["gamma"]}
            for condition in plan["conditions"]
        }
    identity = hashlib.sha256((directory / "settings.json").read_bytes()).hexdigest()
    selected = {}
    for condition in plan["conditions"]:
        record = read_json(directory / "tuning" / condition / "selection.json")
        if record["condition"] != condition or record["study_sha256"] != identity:
            raise ValueError("selected learning rate belongs to another experiment/condition")
        selected[condition] = record
    return selected


def convergence_rows(frame, ratios):
    """Summarize observed MetaMathQA loss crossings in optimizer steps and input tokens."""
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    frame = frame[(frame.measurement == "metamathqa-development") & (frame.metric == "answer_nll")]
    rows = []
    for (condition, seed), trajectory in frame.groupby(["condition", "seed"], sort=False):
        trajectory = trajectory.sort_values("step")
        if trajectory.iloc[0].step != 0 or trajectory.example_ids_json.nunique() != 1:
            raise ValueError("convergence requires step-0 loss on a fixed development subset")
        for ratio in ratios:
            threshold = float(trajectory.iloc[0].value * ratio)
            crossed = trajectory[trajectory.value <= threshold]
            first = crossed.iloc[0] if not crossed.empty else None
            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "target_ratio": ratio,
                    "target_loss": threshold,
                    "reached": first is not None,
                    "first_observed_step": int(first.step) if first is not None else None,
                    "input_tokens": int(first.cumulative_input_tokens)
                    if first is not None
                    else None,
                    "last_observed_step": int(trajectory.iloc[-1].step),
                }
            )
    return rows


def search_report(directory, output, plan, selected):
    rows = []
    for condition in plan["conditions"]:
        root = directory / "tuning" / condition
        promoted = read_json(root / "promotions.json")["learning_rates"]
        for stage, step, rates in (
            ("screen", plan["epoch_steps"], plan["learning_rates"]),
            ("finalist", plan["horizon"], promoted),
        ):
            for lr in rates:
                candidate = root / f"lr-{lr:g}"
                path = candidate / "measurements/gsm8k-development" / f"step-{step}/metrics.json"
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
                        "failure": read_json(failure)["reason"] if failure.exists() else None,
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(output / "lr-search.csv", index=False)
    plt = pyplot()
    columns = min(4, len(plan["conditions"]))
    figure, axes = plt.subplots(
        math.ceil(len(plan["conditions"]) / columns),
        columns,
        figsize=(4 * columns, 3.5 * math.ceil(len(plan["conditions"]) / columns)),
        squeeze=False,
        constrained_layout=True,
    )
    for axis, condition in zip(axes.flat, plan["conditions"], strict=False):
        for stage, points in table[
            (table.condition == condition) & (table.status == "complete")
        ].groupby("stage"):
            points = points.sort_values("learning_rate")
            axis.plot(points.learning_rate, points.accuracy, marker="o", label=stage)
        axis.axvline(
            selected[condition]["learning_rate"], color="black", linestyle="--", label="selected"
        )
        axis.set(
            xscale="log", xlabel="Learning rate", ylabel="Development accuracy (%)", title=condition
        )
        axis.legend(fontsize=7)
    for axis in list(axes.flat)[len(plan["conditions"]) :]:
        axis.remove()
    figure.savefig(output / "figures/lr-search.png")
    plt.close(figure)


def endpoint_figures(conditions, contrasts, base_accuracy, output):
    plt = pyplot()
    figure, axis = plt.subplots(figsize=(max(6, len(conditions)), 4), constrained_layout=True)
    axis.errorbar(
        conditions.index,
        conditions.accuracy_mean.to_numpy(),
        yerr=conditions.accuracy_seed_sd.to_numpy(),
        fmt="o",
        capsize=4,
    )
    axis.axhline(base_accuracy, color="gray", linestyle="--", label="Base model")
    axis.set(ylabel="GSM8K test accuracy (%)", title="Mean and SD across confirmation seeds")
    axis.legend()
    figure.savefig(output / "final-accuracy.png")
    plt.close(figure)
    if not contrasts.empty:
        figure, axis = plt.subplots(
            figsize=(8, max(3, 0.55 * len(contrasts))), constrained_layout=True
        )
        means = contrasts.mean_pp.to_numpy()
        axis.errorbar(
            means,
            contrasts.contrast.to_numpy(),
            xerr=[
                means - contrasts.lower_95_pp.to_numpy(),
                contrasts.upper_95_pp.to_numpy() - means,
            ],
            fmt="o",
            capsize=4,
        )
        axis.axvline(0, color="gray", linestyle="--")
        axis.set(
            xlabel="Accuracy difference (percentage points)",
            title="Paired-seed 95% t intervals; J primary",
        )
        figure.savefig(output / "contrasts.png")
        plt.close(figure)


def analyze(directory, plan, resamples=10000):
    """Require the planned pairs and measurements, then write paper tables and figures."""
    selected = selections(directory, plan)
    correct, seeds, baseline = load_test_results(
        directory, plan, selected, parse_answer=parse_answer
    )
    measurements = measurement_rows(directory, plan, selected, parse_answer=parse_answer)
    contrasts = summarize_contrasts(
        correct,
        conditions=plan["conditions"],
        resamples=resamples,
        margin=plan.get("practical_margin_pp", 2),
    )
    output = directory / "analysis"
    (output / "figures").mkdir(parents=True, exist_ok=True)
    seeds.to_csv(output / "seed-results.csv", index=False)
    conditions = seeds.groupby("condition", sort=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_seed_sd=("accuracy", "std"),
        answer_nll_mean=("answer_nll", "mean"),
        seeds=("seed", "nunique"),
        rank=("rank", "first"),
        learning_rate=("learning_rate", "first"),
        gamma=("gamma", "first"),
    )
    conditions = conditions.reindex(plan["conditions"])
    conditions.to_csv(output / "condition-results.csv")
    contrast_table = pd.DataFrame(
        [
            {
                "contrast": name,
                "mean_pp": record["mean_pp"],
                "seed_sd_pp": record["seed_sd_pp"],
                "lower_95_pp": record["paired_seed_t_95_pp"][0],
                "upper_95_pp": record["paired_seed_t_95_pp"][1],
                "question_lower_95_pp": record["paired_question_bootstrap_95_pp"][0],
                "question_upper_95_pp": record["paired_question_bootstrap_95_pp"][1],
                "interpretation": record["interpretation"],
                "primary": record["primary"],
            }
            for name, record in contrasts.items()
        ]
    )
    contrast_table.to_csv(output / "contrasts.csv", index=False)
    write_json(
        output / "statistics.json",
        {
            "contrasts": contrasts,
            "conditions": plan["conditions"],
            "confirmation_seeds": plan["confirmation_seeds"],
            "test_count": plan["test_count"],
            "datasets": plan.get("datasets", {}),
            "base_reference": baseline,
            "selected_learning_rates": {
                name: row["learning_rate"] for name, row in selected.items()
            },
            "boundary_winners": [
                name for name, row in selected.items() if row.get("boundary", False)
            ],
            "numerical_failures": {
                name: row.get("numerical_failures", []) for name, row in selected.items()
            },
            "bootstrap_seed": 722,
            "bootstrap_resamples": resamples,
            "interval_scope": (
                "Seed intervals condition on test questions; "
                "question intervals condition on fitted models."
            ),
            "selection_scope": (
                "Each condition uses its selected 1.5B learning rate."
                if "fixed_learning_rates" in plan
                else "Results condition on the declared LR grid and screening/promotion procedure."
            ),
        },
    )
    measurements.to_csv(output / "measurements.csv", index=False)
    endpoint_figures(conditions, contrast_table, baseline["accuracy"], output / "figures")
    plot_learning_curves(measurements, output / "figures")
    if "learning_rates" in plan:
        pd.DataFrame(convergence_rows(measurements, plan["convergence_ratios"])).to_csv(
            output / "convergence.csv", index=False
        )
        search_report(directory, output, plan, selected)
    print(f"Analysis: {output}")
