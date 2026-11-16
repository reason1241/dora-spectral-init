"""Development measurements and scoring for GSM8K."""

import math
import time

from dora_spectral.common.io import read_json, write_json
from dora_spectral.common.schedules import tracking_settings
from dora_spectral.engine.training import measure_time
from dora_spectral.evaluation import answer_nll
from dora_spectral.tasks.gsm8k import evaluate_gsm8k


def development_evaluator(
    model,
    tokenizer,
    train_rows,
    development_rows,
    *,
    config,
    measurements,
    directory,
    budget,
    device="cuda",
):
    """Return measurement steps and a callback for tokenized GSM8K development rows."""
    if len(measurements.epoch_counts) != config["epochs"]:
        raise ValueError("provide one development evaluation count per training epoch")
    epoch_steps = math.ceil(len(train_rows) / config["batch_size"])
    config = dict(config, tracking=measurements.tracking(epoch_steps * config["epochs"]))
    schedule = tracking_settings(
        config, epoch_steps * config["epochs"], epoch_steps, len(development_rows)
    )
    epochs = {epoch_steps * n: count for n, count in enumerate(measurements.epoch_counts, 1)}
    points = set(schedule["loss"]["steps"]) | set(epochs)

    def measure(step, progress):
        for earlier in points:
            if earlier >= step:
                continue
            if earlier in schedule["loss"]["steps"]:
                if not (directory / f"tracking/step-{earlier}/loss.json").exists():
                    raise ValueError(f"missing loss measurement at step {earlier}")
            if earlier in epochs:
                if not (directory / f"development-step-{earlier}/metrics.json").exists():
                    raise ValueError(f"missing epoch measurement at step {earlier}")
        endpoint = directory / f"development-step-{step}"
        if step in epochs and not (endpoint / "metrics.json").exists():
            began = time.monotonic()
            nll = answer_nll(model, development_rows, config, budget, device)
            nll_seconds = time.monotonic() - began
            result = evaluate_gsm8k(
                model,
                tokenizer,
                development_rows[: epochs[step]],
                config,
                endpoint,
                budget,
                device,
            )
            write_json(
                endpoint / "metrics.json",
                dict(result, answer_nll=nll, answer_nll_seconds=nll_seconds),
            )
        options = schedule["loss"]
        path = directory / f"tracking/step-{step}/loss.json"
        if step not in options["steps"] or path.exists():
            return
        subset = development_rows[: options["examples"]]
        timing_path = directory / "evaluation-timing.json"
        timings = read_json(timing_path) if timing_path.exists() else {}
        try:
            if step in epochs and len(subset) == len(development_rows):
                metrics = read_json(endpoint / "metrics.json")
                value = metrics["answer_nll"]
                timings["answer_nll"] = timings.get("answer_nll", 0) + metrics.get(
                    "answer_nll_seconds", 0
                )
            else:
                with measure_time(timings, "answer_nll", device):
                    value = answer_nll(model, subset, config, budget, device)
        finally:
            write_json(timing_path, timings)
        write_json(
            path,
            {
                "step": step,
                "split": "development",
                "rank": config["rank"],
                "gamma": config["gamma"],
                "learning_rate": config["learning_rate"],
                "cumulative_examples": progress.get("cumulative_examples", 0),
                "cumulative_supervised_tokens": progress.get("cumulative_supervised_tokens", 0),
                "training_seconds": progress.get("phase_seconds", {}).get("training", 0),
                "training_elapsed_seconds": progress.get("seconds", 0),
                "timing_definition": (
                    "training excludes diagnostics/checkpoints; evaluation is separate"
                ),
                "answer_nll": value,
                "count": len(subset),
                "example_ids": [row["id"] for row in subset],
                "evaluation_seconds": sum(timings.values()),
            },
        )

    return points, measure


def score(model, tokenizer, rows, config, directory, budget, device="cuda"):
    """Return generation metrics and answer-token NLL for tokenized GSM8K rows."""
    nll = answer_nll(model, rows, config, budget, device)
    return dict(
        evaluate_gsm8k(model, tokenizer, rows, config, directory, budget, device), answer_nll=nll
    )
