"""Paired results and measured convergence for tuned MetaMathQA experiments."""

import hashlib
import json

from dora_spectral.common.io import read_json, write_csv, write_json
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
            paths = []
            for step in points:
                names = ["metamathqa-development"]
                if step % epoch == 0:
                    names.append("gsm8k-development")
                if step == plan["horizon"]:
                    names.append("metamathqa-development-full")
                paths.extend(
                    root / "measurements" / name / f"step-{step}" / "metrics.json" for name in names
                )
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
    ):
        subset = [row for row in rows if row["measurement"] == name]
        if not subset:
            raise ValueError(f"missing confirmation measurements: {name}")
        figures = output / "figures" / name
        figures.mkdir(parents=True, exist_ok=True)
        plot_learning_curves(subset, figures, "per-condition LR tuning; fixed γ=1", metrics=metrics)
    write_csv(output / "seed-results.csv", table)
    write_csv(
        output / "measurements.csv", rows, fields=sorted({key for row in rows for key in row})
    )
    write_csv(output / "convergence.csv", convergence_rows(rows, plan["convergence_ratios"]))
    print(f"Analysis: {output}")
