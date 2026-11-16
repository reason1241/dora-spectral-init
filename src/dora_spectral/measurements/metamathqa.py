"""The tuned math recipe's declared measurement steps and fixed development subsets."""

import random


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
    return sorted(
        set(measurement_steps(epoch_steps, epochs, interval))
        | ({100} if epoch_steps * epochs >= 100 else set())
    )


def measurement_plan(
    epoch_steps,
    epochs,
    metamath_rows,
    gsm_rows,
    *,
    confirmation,
    interval=500,
    subset_size=500,
    subset_seed=42,
    accuracy_interval=1000,
    accuracy_subset_size=128,
):
    """Return metric names, steps and exact example IDs, saved unchanged with each run."""
    meta_ids = [row["id"] for row in metamath_rows]
    gsm_ids = [row["id"] for row in gsm_rows]
    plan = {
        "metamathqa-development": {
            "dataset": "metamathqa",
            "metrics": ["answer_nll"],
            "steps": measurement_steps(epoch_steps, epochs, interval),
            "example_ids": random.Random(subset_seed).sample(
                meta_ids, min(subset_size, len(meta_ids))
            ),
        },
        "gsm8k-development": {
            "dataset": "gsm8k",
            "metrics": ["accuracy", "answer_nll"],
            "steps": list(range(0, epoch_steps * epochs + 1, epoch_steps)),
            "example_ids": gsm_ids,
        },
        "metamathqa-development-full": {
            "dataset": "metamathqa",
            "metrics": ["answer_nll"],
            "steps": [epoch_steps * epochs],
            "example_ids": meta_ids,
        },
    }
    if confirmation:
        plan["gsm8k-development-subset"] = {
            "dataset": "gsm8k",
            "metrics": ["accuracy"],
            "steps": accuracy_steps(epoch_steps, epochs, accuracy_interval),
            "example_ids": gsm_ids[:accuracy_subset_size],
            "reuse_from": "gsm8k-development",
        }
    return plan
