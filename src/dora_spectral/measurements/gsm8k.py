"""Development measurements and scoring for GSM8K."""

import time
from dataclasses import dataclass

from dora_spectral.common.io import write_json
from dora_spectral.common.progress import Progress
from dora_spectral.common.schedules import resolve_steps
from dora_spectral.data.gsm8k import digest, prompt
from dora_spectral.data.gsm8k_answers import parse_answer, score_answer
from dora_spectral.evaluation import answer_nll, generate_responses


@dataclass(frozen=True)
class Measurements:
    """Development loss steps and generated-answer counts at each epoch."""

    loss_steps: tuple = (0, 10, 25, 50, 100, "epochs", "final")
    loss_examples: int = 500
    epoch_counts: tuple = (128, 128, 500)

    def plan(self, epoch_steps, epochs, rows):
        """Return explicit loss/accuracy schedules and their development example IDs."""
        if len(self.epoch_counts) != epochs:
            raise ValueError("provide one development evaluation count per training epoch")
        horizon = epoch_steps * epochs
        loss_steps = [s for s in self.loss_steps if not isinstance(s, int) or s <= horizon]
        ids = [row["id"] for row in rows]
        plan = {
            "gsm8k-development-loss": {
                "dataset": "gsm8k",
                "metrics": ["answer_nll"],
                "steps": resolve_steps(list(loss_steps), horizon, epoch_steps),
                "example_ids": ids[: self.loss_examples],
            },
            "gsm8k-development": {
                "dataset": "gsm8k",
                "metrics": ["accuracy"],
                "steps": [epoch_steps * n for n in range(1, epochs + 1)],
                "example_ids": ids,
                "counts": {
                    str(epoch_steps * n): min(count, len(ids))
                    for n, count in enumerate(self.epoch_counts, 1)
                },
            },
        }
        plan["gsm8k-development-subset"] = {
            "dataset": "gsm8k",
            "metrics": ["accuracy"],
            "steps": plan["gsm8k-development"]["steps"],
            "example_ids": ids[: min(self.epoch_counts)],
            "reuse_from": "gsm8k-development",
        }
        return plan


def score_predictions(rows, responses):
    """Attach GSM8K identities, exact numeric answers, and correctness to generated text."""
    return [
        {
            "id": row["id"],
            "question_sha256": digest(row["question"]),
            "reference_answer": str(parse_answer(row["answer"])),
            **response,
            "parsed": str(parsed)
            if (parsed := parse_answer(response["text"])) is not None
            else None,
            "correct": score_answer(response["text"], row["answer"], response["truncated"]),
        }
        for row, response in zip(rows, responses, strict=True)
    ]


def measurement_label(directory):
    """Name the run and measurement for progress lines without extra plumbing."""
    run = next((path for path in directory.parents if (path / "run.json").exists()), None)
    if run is None:
        return directory.name
    return f"{run.name} {directory.parent.name}/{directory.name}"


def evaluate_gsm8k(model, tokenizer, rows, config, directory, budget, device="cuda"):
    """Generate and score GSM8K; save predictions and summary metrics."""
    predictions = []
    began = time.monotonic()
    progress = Progress(f"generate {measurement_label(directory)}", len(rows))
    progress.emit(f"generating {len(rows)} answers, up to {config['max_new_tokens']} new tokens")
    for offset in range(0, len(rows), config["evaluation_batch_size"]):
        batch = [
            rows[i] for i in range(offset, min(offset + config["evaluation_batch_size"], len(rows)))
        ]
        responses = generate_responses(
            model,
            tokenizer,
            [prompt(row["question"]) for row in batch],
            max_new_tokens=config["max_new_tokens"],
            budget=budget,
            device=device,
        )
        predictions.extend(score_predictions(batch, responses))
        progress.advance(len(batch))
    result = {
        "count": len(rows),
        "accuracy": 100 * sum(r["correct"] for r in predictions) / len(rows),
        "truncation_rate": sum(r["truncated"] for r in predictions) / len(rows),
        "parse_failure_rate": sum(r["parsed"] is None for r in predictions) / len(rows),
        "example_ids": [row["id"] for row in rows],
        "decoding": {"do_sample": False, "max_new_tokens": config["max_new_tokens"]},
        "seconds": time.monotonic() - began,
    }
    write_json(directory / "predictions.json", predictions)
    return result


def score(model, tokenizer, rows, config, directory, budget, device="cuda"):
    """Return generation metrics and answer-token NLL for tokenized GSM8K rows."""
    label = measurement_label(directory)
    print(f"[score {label}] answer NLL over {len(rows)} examples", flush=True)
    nll = answer_nll(model, rows, config, budget, device, tokenizer=tokenizer)
    return dict(
        evaluate_gsm8k(model, tokenizer, rows, config, directory, budget, device), answer_nll=nll
    )
