"""Scheduled MetaMathQA loss and GSM8K benchmark measurements."""

import math
import random
import time

from dora_spectral.common.io import read_json, write_json
from dora_spectral.engine.training import NumericalFailure
from dora_spectral.evaluation import answer_nll
from dora_spectral.tasks.gsm8k import evaluate_gsm8k
from dora_spectral.workflows.gsm8k_evaluation import score


def metric_path(directory, dataset, step):
    return directory / "measurements" / dataset / f"step-{step}" / "metrics.json"


def measurement_steps(epoch_steps, epochs, interval):
    horizon = epoch_steps * epochs
    return sorted(
        {
            0,
            *range(interval, horizon + 1, interval),
            *(epoch_steps * epoch for epoch in range(1, epochs + 1)),
        }
    )


def accuracy_steps(epoch_steps, epochs, interval=1000):
    """Return completed updates for the fixed-subset accuracy trajectory."""
    horizon = epoch_steps * epochs
    return sorted(
        set(measurement_steps(epoch_steps, epochs, interval)) | ({100} if horizon >= 100 else set())
    )


def evaluation_callback(
    model,
    tokenizer,
    *,
    train_rows,
    metamath_rows,
    gsm_rows,
    config,
    directory,
    budget,
    interval=500,
    subset_size=500,
    subset_seed=42,
    gsm_accuracy_steps=(),
    accuracy_subset_size=128,
    device="cuda",
):
    """Return steps and a callback writing separate, resumable dataset measurements.

    Frequent MetaMathQA loss uses a fixed subset; final loss also covers its full
    development split. GSM8K uses full epoch evaluations; gsm_accuracy_steps opts
    into an additional fixed-subset accuracy trajectory.
    """
    epoch_steps = math.ceil(len(train_rows) / config["batch_size"])
    horizon = epoch_steps * config["epochs"]
    loss_steps = measurement_steps(epoch_steps, config["epochs"], interval)
    epoch_points = list(range(0, horizon + 1, epoch_steps))
    schedule = {
        "metamathqa-development": loss_steps,
        "gsm8k-development": epoch_points,
        "gsm8k-development-subset": gsm_accuracy_steps,
        "metamathqa-development-full": [horizon],
    }
    steps = sorted({step for points in schedule.values() for step in points})
    subset = random.Random(subset_seed).sample(metamath_rows, min(subset_size, len(metamath_rows)))

    def requirements(step):
        return [name for name, points in schedule.items() if step in points]

    def measure(step, progress):
        for earlier in steps:
            if earlier >= step:
                break
            for name in requirements(earlier):
                if not metric_path(directory, name, earlier).exists():
                    raise ValueError(
                        f"missing {name} measurement before checkpoint: step {earlier}"
                    )
        if step not in steps:
            return
        for name in requirements(step):
            path = metric_path(directory, name, step)
            if path.exists():
                continue
            rows = (
                (gsm_rows[:accuracy_subset_size] if name.endswith("-subset") else gsm_rows)
                if name.startswith("gsm8k")
                else (metamath_rows if name.endswith("-full") else subset)
            )
            began = time.monotonic()
            if name == "gsm8k-development-subset":
                full = metric_path(directory, "gsm8k-development", step)
                if step in epoch_points:
                    predictions = read_json(full.parent / "predictions.json")[: len(rows)]
                    write_json(path.parent / "predictions.json", predictions)
                    full_metrics = read_json(full)
                    metrics = {
                        "accuracy": 100 * sum(row["correct"] for row in predictions) / len(rows),
                        "truncation_rate": sum(row["truncated"] for row in predictions) / len(rows),
                        "parse_failure_rate": sum(row["parsed"] is None for row in predictions)
                        / len(rows),
                        "decoding": full_metrics["decoding"],
                        "reused_from": str(full.relative_to(directory)),
                    }
                else:
                    metrics = evaluate_gsm8k(
                        model, tokenizer, rows, config, path.parent, budget, device
                    )
            elif name == "gsm8k-development":
                metrics = score(model, tokenizer, rows, config, path.parent, budget, device)
            else:
                metrics = {"answer_nll": answer_nll(model, rows, config, budget, device)}
            if "answer_nll" in metrics and not math.isfinite(metrics["answer_nll"]):
                raise NumericalFailure("nonfinite development loss")
            write_json(
                path,
                {
                    **metrics,
                    "dataset": name.split("-development")[0],
                    "split": "development",
                    "step": step,
                    "count": len(rows),
                    "example_ids": [row["id"] for row in rows],
                    "supervised_tokens": sum(
                        sum(token != -100 for token in row["labels"][1:]) for row in rows
                    ),
                    **({"loss_unit": "nats_per_answer_token"} if "answer_nll" in metrics else {}),
                    "evaluation_seconds": 0
                    if "reused_from" in metrics
                    else time.monotonic() - began,
                    "training_seconds": progress.get("phase_seconds", {}).get("training", 0),
                    "training_elapsed_seconds": progress["seconds"],
                    "cumulative_examples": progress["cumulative_examples"],
                    "cumulative_supervised_tokens": progress["cumulative_supervised_tokens"],
                },
            )

    return steps, measure


def development_result(directory, step):
    return read_json(metric_path(directory, "gsm8k-development", step))
