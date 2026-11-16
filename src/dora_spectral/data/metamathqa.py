"""Prepare source-grouped MetaMathQA training and development examples."""

import hashlib
import random
from collections import defaultdict

from dora_spectral.data.batching import encode_completion


def question_key(text):
    return " ".join(text.split()).casefold()


def encode_example(tokenizer, row, index):
    response = row["response"]
    if "The answer is:" in response:
        reasoning, answer = response.rsplit("The answer is:", 1)
        response = reasoning.rstrip() + "\n#### " + answer.strip()
    return {
        "id": index,
        "question": row["query"],
        "original_question": row["original_question"],
        "answer": response,
        **encode_completion(tokenizer, f"Question: {row['query']}\nAnswer:", " " + response),
    }


def prepare_examples(
    examples,
    tokenizer,
    *,
    sample_size,
    seed,
    max_length,
    development_groups=500,
    excluded_questions=(),
):
    """Split source-question groups, then sample eligible training rows.

    Inputs: query/response/original_question rows, tokenizer, training sample_size
    (None means all), seed, max_length, development_groups, excluded question strings.
    Returns: ({train, development} tokenized rows, split/filter counts).
    Length filtering applies to both splits; sample_size applies only to training.
    """
    if development_groups < 0:
        raise ValueError("development_groups must be nonnegative")
    groups = defaultdict(list)
    blocked = {question_key(question) for question in excluded_questions}
    blocked_groups = set()
    for index, row in enumerate(examples):
        key = question_key(row["original_question"])
        groups[key].append(index)
        if key in blocked or question_key(row["query"]) in blocked:
            blocked_groups.add(key)
    eligible = sorted(
        groups.keys() - blocked_groups,
        key=lambda key: hashlib.sha256(f"metamath-split-v1\n{seed}\n{key}".encode()).hexdigest(),
    )
    if development_groups >= len(eligible):
        raise ValueError("not enough MetaMathQA source groups for training and development")
    development_ids = [index for key in eligible[:development_groups] for index in groups[key]]
    candidates = [index for key in eligible[development_groups:] for index in groups[key]]
    random.Random(seed).shuffle(candidates)
    development, development_overlong = [], 0
    for index in development_ids:
        encoded = encode_example(tokenizer, examples[index], index)
        if len(encoded["input_ids"]) > max_length:
            development_overlong += 1
        else:
            development.append(encoded)
    if development_groups and not development:
        raise ValueError("no MetaMathQA development examples remain after length filtering")
    rows, overlong = [], 0
    for index in candidates:
        encoded = encode_example(tokenizer, examples[index], index)
        if len(encoded["input_ids"]) > max_length:
            overlong += 1
            continue
        rows.append(encoded)
        if sample_size is not None and len(rows) == sample_size:
            break
    if not rows or (sample_size is not None and len(rows) != sample_size):
        raise ValueError("not enough MetaMathQA examples after overlap and length filtering")
    return {"train": rows, "development": development}, {
        "source_count": len(examples),
        "overlap_excluded": sum(len(groups[key]) for key in blocked_groups),
        "length_excluded_before_sample_completion": overlong,
        "count": len(rows),
        "development_count": len(development),
        "development_length_excluded": development_overlong,
        "retained_training_groups": len({question_key(row["original_question"]) for row in rows}),
        "retained_development_groups": len(
            {question_key(row["original_question"]) for row in development}
        ),
        "split_policy": "normalized-original-question-sha256-v1",
    }
