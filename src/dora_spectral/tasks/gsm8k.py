"""GSM8K training-derived splits; official test data is never loaded here."""

import hashlib
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from dora_spectral.engine.training import write_json
from dora_spectral.evaluation import generate_responses


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def split_examples(examples: list[dict]) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for index, example in enumerate(examples):
        row = {"id": index, **example}
        groups[" ".join(row["question"].split()).casefold()].append(row)
    ordered = sorted(
        groups.values(), key=lambda rows: digest("dora-gsm8k-v1\n" + rows[0]["question"])
    )
    result = {"pilot": [], "development": [], "train": []}
    for rows in ordered:
        partition = (
            "pilot"
            if len(result["pilot"]) < 500
            else ("development" if len(result["development"]) < 500 else "train")
        )
        result[partition].extend(rows)
    return result


def prompt(question: str) -> str:
    return f"Question: {question}\nAnswer:"


def encode_example(tokenizer, example: dict) -> dict:
    # Encode the inference prefix separately: every prefix token is masked.
    prefix = tokenizer.encode(prompt(example["question"]), add_special_tokens=False)
    answer = " " + re.sub(r"<<.*?>>", "", example["answer"])
    target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    return {**example, "input_ids": prefix + target, "labels": [-100] * len(prefix) + target}


def parse_answer(text: str) -> Fraction | None:
    if "####" not in text:
        return None
    value = text.rsplit("####", 1)[1].strip()
    match = re.fullmatch(
        r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/[+-]?\d+)?)\s*[.!]?", value
    )
    if not match:
        return None
    try:
        value = match[1].replace(",", "")
        if "/" in value:
            numerator, denominator = value.split("/")
            return Fraction(Decimal(numerator)) / Fraction(Decimal(denominator))
        return Fraction(Decimal(value))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def score_answer(text: str, reference: str, truncated: bool = False) -> bool:
    predicted, expected = parse_answer(text), parse_answer(reference)
    return (
        not truncated and predicted is not None and expected is not None and predicted == expected
    )


@dataclass
class PreparedData:
    examples: dict
    metadata: dict

    @property
    def train(self):
        return self.examples["train"]

    @property
    def development(self):
        return self.examples["development"]


def prepare_examples(examples, tokenizer, *, max_length=1024, validation_examples=500):
    """Preserve the existing grouped split, masking, and training-only filtering."""
    partitions = split_examples(list(examples))
    encoded = {
        key: [encode_example(tokenizer, row) for row in rows] for key, rows in partitions.items()
    }
    excluded = [row["id"] for row in encoded["train"] if len(row["input_ids"]) > max_length]
    encoded["train"] = [row for row in encoded["train"] if len(row["input_ids"]) <= max_length]
    if len(encoded["pilot"]) != validation_examples:
        raise ValueError("duplicate grouping changed pilot count; revise/freeze config explicitly")
    if len(encoded["train"]) < 32:
        raise ValueError("not enough training examples after length filtering")
    for rows in partitions.values():
        if any(parse_answer(row["answer"]) is None for row in rows):
            raise ValueError("dataset contains an unparseable reference answer")
    metadata = {
        "counts": {key: len(rows) for key, rows in encoded.items()},
        "split_ids": {key: [row["id"] for row in rows] for key, rows in partitions.items()},
        "excluded_training_ids": excluded,
        "lengths": {
            key: {
                "max": max(len(row["input_ids"]) for row in rows),
                "mean": sum(len(row["input_ids"]) for row in rows) / len(rows),
            }
            for key, rows in encoded.items()
        },
    }
    return PreparedData(encoded, metadata)


def load_gsm8k(tokenizer, *, revision, dataset_id="openai/gsm8k", max_length=1024):
    from datasets import load_dataset

    rows = load_dataset(
        "parquet",
        data_files={
            "train": f"hf://datasets/{dataset_id}@{revision}/main/train-00000-of-00001.parquet"
        },
        split="train",
    )
    return prepare_examples(rows, tokenizer, max_length=max_length)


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


def evaluate_gsm8k(model, tokenizer, rows, config, directory, budget, device="cuda"):
    """Generate and score GSM8K, retaining the existing output format and progress files."""
    predictions = []
    began = time.monotonic()
    for offset in range(0, len(rows), config["evaluation_batch_size"]):
        batch = rows[offset : offset + config["evaluation_batch_size"]]
        responses = generate_responses(
            model,
            tokenizer,
            [prompt(row["question"]) for row in batch],
            max_new_tokens=config["max_new_tokens"],
            budget=budget,
            device=device,
        )
        predictions.extend(score_predictions(batch, responses))
        write_json(directory / "predictions.json", predictions)
    result = {
        "count": len(rows),
        "accuracy": 100 * sum(r["correct"] for r in predictions) / len(rows),
        "truncation_rate": sum(r["truncated"] for r in predictions) / len(rows),
        "parse_failure_rate": sum(r["parsed"] is None for r in predictions) / len(rows),
        "example_ids": [row["id"] for row in rows],
        "decoding": {"do_sample": False, "max_new_tokens": config["max_new_tokens"]},
        "seconds": time.monotonic() - began,
    }
    write_json(directory / "evaluation.json", result)
    return result
