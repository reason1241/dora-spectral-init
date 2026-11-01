"""Scheduled development measurements, separate from finalist selection."""

import contextlib
import json
import math
import random

import numpy as np
import torch

from dora_spectral.engine.training import (
    answer_nll,
    evaluate,
    measure_time,
    train,
    write_json,
)
from dora_spectral.workflows.config import tracking_settings


@contextlib.contextmanager
def evaluation_state(model, tokenizer):
    """Evaluation must not alter the next training update, including on interruption."""
    modes = [(module, module.training) for module in model.modules()]
    cache, padding = model.config.use_cache, tokenizer.padding_side
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        for module, mode in modes:
            module.training = mode
        model.config.use_cache = cache
        tokenizer.padding_side = padding
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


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
):
    """Write one atomic result per metric/step; reuse endpoint predictions when possible."""
    destination = directory / "tracking" / f"step-{step}"
    timing_path = directory / "evaluation-timing.json"
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    summary_path = directory / "training-summary.json"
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
    """Stop at measurement steps using the existing full-horizon checkpoint/resume path.

    The caller evaluates the target for selection, then records its tracking metrics using
    those predictions. This avoids generating the same endpoint answers twice.
    """
    schedule = schedules(config, train_rows, development_rows)
    points = sorted(set(schedule["accuracy"]["steps"]) | set(schedule["loss"]["steps"]))
    checkpoint = directory / "checkpoint.pt"
    start = 0
    if checkpoint.exists():
        start = torch.load(checkpoint, map_location="cpu", weights_only=False)["step"]
        if start > target:
            raise ValueError("checkpoint is beyond the requested training target")
        # Restore parameters, optimizer provenance, and RNG before retrying a measurement.
        train(model, train_rows, config, seed, start, directory, budget, metadata, device)
    for name, options in schedule.items():
        for step in options["steps"]:
            if step < start and not (directory / f"tracking/step-{step}/{name}.json").exists():
                raise ValueError(f"missing {name} measurement at step {step} before checkpoint")
    completed = start
    for step in points:
        if step < start or step >= target:
            continue
        if step > completed:
            train(model, train_rows, config, seed, step, directory, budget, metadata, device)
            completed = step
        record_evaluation(
            model, tokenizer, development_rows, config, schedule, step, directory, budget, device
        )
    train(model, train_rows, config, seed, target, directory, budget, metadata, device)
    return schedule
