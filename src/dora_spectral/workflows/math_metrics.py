"""Scheduled MetaMathQA loss and GSM8K benchmark measurements."""

import math
import random
import time

from dora_spectral.common.io import read_json, write_json
from dora_spectral.engine.training import NumericalFailure
from dora_spectral.evaluation import answer_nll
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
    device="cuda",
):
    """Return steps and a callback writing separate, resumable dataset measurements.

    Frequent MetaMathQA loss uses a fixed subset; final loss also covers its full
    development split. GSM8K loss/accuracy covers all supplied rows at epoch boundaries.
    """
    epoch_steps = math.ceil(len(train_rows) / config["batch_size"])
    horizon = epoch_steps * config["epochs"]
    steps = measurement_steps(epoch_steps, config["epochs"], interval)
    subset = random.Random(subset_seed).sample(metamath_rows, min(subset_size, len(metamath_rows)))

    def requirements(step):
        names = ["metamathqa-development"]
        if step % epoch_steps == 0:
            names.append("gsm8k-development")
        if step == horizon:
            names.append("metamathqa-development-full")
        return names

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
                gsm_rows
                if name.startswith("gsm8k")
                else (metamath_rows if name.endswith("-full") else subset)
            )
            began = time.monotonic()
            if name.startswith("gsm8k"):
                metrics = score(model, tokenizer, rows, config, path.parent, budget, device)
            else:
                metrics = {"answer_nll": answer_nll(model, rows, config, budget, device)}
            if not math.isfinite(metrics["answer_nll"]):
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
                    "loss_unit": "nats_per_answer_token",
                    "evaluation_seconds": time.monotonic() - began,
                    "training_seconds": progress.get("phase_seconds", {}).get("training", 0),
                    "training_elapsed_seconds": progress["seconds"],
                    "cumulative_examples": progress["cumulative_examples"],
                    "cumulative_supervised_tokens": progress["cumulative_supervised_tokens"],
                },
            )

    return steps, measure


def development_result(directory, step):
    return read_json(metric_path(directory, "gsm8k-development", step))
