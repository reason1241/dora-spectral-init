"""Scheduled development measurements, separate from finalist selection."""

import json
import math

from dora_spectral.engine.training import (
    measure_time,
    train,
    write_json,
)
from dora_spectral.evaluation import answer_nll, evaluation_state
from dora_spectral.tasks.gsm8k import evaluate_gsm8k as evaluate
from dora_spectral.workflows.config import tracking_settings


def schedules(config, train_rows, development_rows):
    epoch = math.ceil(len(train_rows) / config["batch_size"])
    return tracking_settings(config, epoch * config["epochs"], epoch, len(development_rows))


def record_evaluation(
    model,
    tokenizer,
    rows,
    config,
    schedule,
    step,
    directory,
    budget,
    device="cuda",
    existing=None,
    existing_nll_seconds=0.0,
    progress=None,
):
    """Write one atomic result per metric/step; reuse endpoint predictions when possible."""
    destination = directory / "tracking" / f"step-{step}"
    timing_path = directory / "evaluation-timing.json"
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    summary_path = directory / "training-summary.json"
    summary = progress
    if summary is None:
        summary = json.loads(summary_path.read_text()) if step and summary_path.exists() else {}
    training_time = summary.get("phase_seconds", {}).get("training", 0.0)
    common = {
        "step": step,
        "split": "development",
        "rank": config["rank"],
        "gamma": config["gamma"],
        "learning_rate": config["learning_rate"],
        "cumulative_examples": summary.get("cumulative_examples", 0),
        "cumulative_supervised_tokens": summary.get("cumulative_supervised_tokens", 0),
        "training_seconds": training_time,
        "training_elapsed_seconds": summary.get("seconds", 0.0),
        "timing_definition": "training excludes diagnostics/checkpoints; evaluation is separate",
    }
    for name in ("loss", "accuracy"):
        options = schedule[name]
        path = destination / f"{name}.json"
        if step not in options["steps"] or path.exists():
            continue
        subset = rows[: options["examples"]]
        with evaluation_state(model, tokenizer):
            try:
                if name == "loss":
                    if existing is not None and len(subset) == len(rows):
                        value = existing["metrics"]["answer_nll"]
                        timings["answer_nll"] = timings.get("answer_nll", 0) + existing_nll_seconds
                    else:
                        with measure_time(timings, "answer_nll", device):
                            value = answer_nll(model, subset, config, budget, device)
                    result = {"answer_nll": value}
                else:
                    if existing is not None and len(existing["predictions"]) >= len(subset):
                        predictions = existing["predictions"][: len(subset)]
                        timings["generation"] = (
                            timings.get("generation", 0) + existing["metrics"]["seconds"]
                        )
                    else:
                        with measure_time(timings, "generation", device):
                            evaluate(model, tokenizer, subset, config, destination, budget, device)
                        predictions = json.loads((destination / "predictions.json").read_text())
                    if [r["id"] for r in predictions] != [r["id"] for r in subset]:
                        raise ValueError("tracking prediction IDs differ from the fixed subset")
                    write_json(destination / "predictions.json", predictions)
                    result = {
                        "accuracy": 100 * sum(r["correct"] for r in predictions) / len(subset),
                        "truncation_rate": sum(r["truncated"] for r in predictions) / len(subset),
                        "parse_failure_rate": sum(r["parsed"] is None for r in predictions)
                        / len(subset),
                        "decoding": {
                            "do_sample": False,
                            "max_new_tokens": config["max_new_tokens"],
                        },
                    }
            finally:
                write_json(timing_path, timings)
        write_json(
            path,
            {
                **common,
                **result,
                "count": len(subset),
                "example_ids": [r["id"] for r in subset],
                "evaluation_seconds": sum(timings.values()),
            },
        )


def train_with_tracking(
    model,
    tokenizer,
    train_rows,
    development_rows,
    config,
    seed,
    target,
    directory,
    budget,
    metadata,
    device="cuda",
):
    """Train once with scheduled development measurements; the caller evaluates the endpoint."""
    schedule = schedules(config, train_rows, development_rows)
    points = set(schedule["accuracy"]["steps"]) | set(schedule["loss"]["steps"])
    points = {step for step in points if step < target}
    starting = True

    def measure(step, progress):
        nonlocal starting
        if starting:
            for name, options in schedule.items():
                for earlier in options["steps"]:
                    path = directory / f"tracking/step-{earlier}/{name}.json"
                    if earlier < step and not path.exists():
                        raise ValueError(
                            f"missing {name} measurement at step {earlier} before checkpoint"
                        )
            starting = False
        if step in points:
            record_evaluation(
                model, tokenizer, development_rows, config, schedule, step, directory,
                budget, device, progress=progress,
            )

    train(
        model, train_rows, config, seed, target, directory, budget, metadata, device,
        evaluation_steps=points, evaluate=measure,
    )
    return schedule
