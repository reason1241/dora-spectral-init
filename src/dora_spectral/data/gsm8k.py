"""GSM8K training-derived splits; official test data is never loaded here."""

import hashlib
import re
from collections import defaultdict

from dora_spectral.data.batching import encode_completion
from dora_spectral.data.gsm8k_answers import parse_answer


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
    answer = " " + re.sub(r"<<.*?>>", "", example["answer"])
    return {**example, **encode_completion(tokenizer, prompt(example["question"]), answer)}


def prepare_examples(examples, tokenizer, *, max_length=1024, validation_examples=500):
    """Split question groups, encode answers, and filter long training examples."""
    partitions = split_examples(list(examples))
    encoded = {
        key: [encode_example(tokenizer, row) for row in rows] for key, rows in partitions.items()
    }
    encoded["train"] = [row for row in encoded["train"] if len(row["input_ids"]) <= max_length]
    if len(encoded["pilot"]) != validation_examples:
        raise ValueError("duplicate grouping changed pilot count; revise/freeze config explicitly")
    for rows in partitions.values():
        if any(parse_answer(row["answer"]) is None for row in rows):
            raise ValueError("dataset contains an unparseable reference answer")
    return encoded
