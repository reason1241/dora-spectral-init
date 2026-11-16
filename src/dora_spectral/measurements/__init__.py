"""Execute the saved development-measurement plan at completed optimizer steps."""

import math

from dora_spectral.common.io import read_json, write_json
from dora_spectral.evaluation import answer_nll
from dora_spectral.measurements.gsm8k import evaluate_gsm8k
from dora_spectral.training import NumericalFailure


def metric_path(directory, name, step):
    return directory / "measurements" / name / f"step-{step}" / "metrics.json"


def evaluation_callback(
    model, tokenizer, *, datasets, plan, config, directory, budget, device="cuda"
):
    """Return scheduled steps and measure(step, progress); completed records are reused."""
    indexed = {name: {row["id"]: row for row in rows} for name, rows in datasets.items()}
    steps = sorted({step for item in plan.values() for step in item["steps"]})

    def complete(name, step):
        path = metric_path(directory, name, step)
        return path.exists() and (
            "accuracy" not in plan[name]["metrics"] or (path.parent / "predictions.json").exists()
        )

    def measure(step, progress):
        for name, item in plan.items():
            for earlier in item["steps"]:
                if earlier < step and not complete(name, earlier):
                    raise ValueError(
                        f"missing {name} measurement before checkpoint: step {earlier}"
                    )
        for name, item in plan.items():
            if step not in item["steps"] or complete(name, step):
                continue
            path = metric_path(directory, name, step)
            ids = item["example_ids"][
                : item.get("counts", {}).get(str(step), len(item["example_ids"]))
            ]
            rows = [indexed[item["dataset"]][key] for key in ids]
            metrics = {}
            reuse = item.get("reuse_from")
            if "accuracy" in item["metrics"]:
                full = metric_path(directory, reuse, step) if reuse else None
                if full and complete(reuse, step):
                    predictions = read_json(full.parent / "predictions.json")[: len(rows)]
                    if [row["id"] for row in predictions] != ids:
                        raise ValueError("reused prediction IDs differ from the measurement plan")
                    write_json(path.parent / "predictions.json", predictions)
                    metrics = {
                        "accuracy": 100 * sum(row["correct"] for row in predictions) / len(rows),
                        "truncation_rate": sum(row["truncated"] for row in predictions) / len(rows),
                        "parse_failure_rate": sum(row["parsed"] is None for row in predictions)
                        / len(rows),
                        "decoding": read_json(full)["decoding"],
                        "reused_from": str(full.relative_to(directory)),
                    }
                else:
                    metrics = evaluate_gsm8k(
                        model, tokenizer, rows, config, path.parent, budget, device
                    )
            if "answer_nll" in item["metrics"]:
                metrics["answer_nll"] = answer_nll(
                    model, rows, config, budget, device, tokenizer=tokenizer
                )
                if not math.isfinite(metrics["answer_nll"]):
                    raise NumericalFailure("nonfinite development loss")
                metrics.update(
                    supervised_tokens=sum(
                        sum(token != -100 for token in row["labels"][1:]) for row in rows
                    ),
                    loss_unit="nats_per_answer_token",
                )
            write_json(
                path,
                dict(
                    metrics,
                    dataset=item["dataset"],
                    split="development",
                    step=step,
                    count=len(rows),
                    example_ids=ids,
                    **progress,
                ),
            )

    return steps, measure
