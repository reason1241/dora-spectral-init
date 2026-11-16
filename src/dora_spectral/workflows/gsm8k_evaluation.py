"""Development measurements and scoring for GSM8K."""

import math
import time

from dora_spectral.engine.tracking import record_evaluation, schedules
from dora_spectral.engine.training import write_json
from dora_spectral.evaluation import answer_nll
from dora_spectral.reporting.results import read_json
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
    schedule = schedules(config, train_rows, development_rows)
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
        existing = None
        if step in epochs:
            existing = {
                "metrics": read_json(endpoint / "metrics.json"),
                "predictions": read_json(endpoint / "predictions.json"),
            }
        record_evaluation(
            model,
            tokenizer,
            development_rows,
            config,
            schedule,
            step,
            directory,
            budget,
            device,
            progress=progress,
            existing=existing,
            existing_nll_seconds=existing["metrics"].get("answer_nll_seconds", 0)
            if existing
            else 0,
        )

    return points, measure


def score(model, tokenizer, rows, config, directory, budget, device="cuda"):
    """Return generation metrics and answer-token NLL for tokenized GSM8K rows."""
    nll = answer_nll(model, rows, config, budget, device)
    return dict(
        evaluate_gsm8k(model, tokenizer, rows, config, directory, budget, device), answer_nll=nll
    )
