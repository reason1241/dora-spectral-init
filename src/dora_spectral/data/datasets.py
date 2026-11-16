"""Pinned math datasets, grouped splits, and one Arrow cache per experiment."""

import hashlib
import json
import random
from dataclasses import asdict, dataclass

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

from dora_spectral.common.io import read_json, write_json
from dora_spectral.data import gsm8k, metamathqa
from dora_spectral.models import load_tokenizer


@dataclass(frozen=True)
class DatasetSpec:
    """Source revision, training sample policy, and held-out source-group count."""

    dataset: str
    revision: str
    split: str = "train"
    sample_size: int | None = None
    seed: int = 42
    development_groups: int = 0


GSM8K = DatasetSpec("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")
METAMATHQA = DatasetSpec(
    "meta-math/MetaMathQA",
    "aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18",
    sample_size=100_000,
    development_groups=500,
)


def _inputs(config, training, evaluation):
    return {
        "training": asdict(training),
        "evaluation": asdict(evaluation),
        "tokenizer": {key: config[key] for key in ("model", "model_revision")},
        "max_length": config["max_length"],
        "validation_examples": config["validation_examples"],
        "preprocessing": "math-grouped-v3",
    }


def _gsm_examples(spec, tokenizer, config):
    source = load_dataset(
        "parquet",
        data_files={
            "train": f"hf://datasets/{spec.dataset}@{spec.revision}/"
            "main/train-00000-of-00001.parquet"
        },
        split="train",
    )
    return gsm8k.prepare_examples(
        source,
        tokenizer,
        max_length=config["max_length"],
        validation_examples=config["validation_examples"],
    )


def prepare(config, directory, training, evaluation):
    """Prepare grouped training/development rows and persist one DatasetDict as Arrow."""
    if (directory / "prepared.json").exists():
        return load_prepared(config, directory, training, evaluation)[0]
    if (
        evaluation.dataset != GSM8K.dataset
        or evaluation.split != "train"
        or evaluation.sample_size is not None
        or evaluation.development_groups
    ):
        raise ValueError("evaluation uses a full GSM8K training-derived development split")
    if training.split != "train" or (training.sample_size is not None and training.sample_size < 1):
        raise ValueError("use the training split and a positive sample size or None")
    tokenizer = load_tokenizer(config["model"], revision=config["model_revision"])
    evaluated = _gsm_examples(evaluation, tokenizer, config)
    held_out = evaluated["pilot"] + evaluated["development"]
    if training.dataset == GSM8K.dataset:
        source = (
            evaluated
            if training.revision == evaluation.revision
            else _gsm_examples(training, tokenizer, config)
        )
        blocked = {metamathqa.question_key(row["question"]) for row in held_out}
        rows = [
            row
            for row in source["train"]
            if metamathqa.question_key(row["question"]) not in blocked
        ]
        if training.sample_size is not None:
            rows = random.Random(training.seed).sample(rows, training.sample_size)
        partitions, counts = {"train": rows}, {"count": len(rows)}
    elif training.dataset == METAMATHQA.dataset:
        source = load_dataset(
            "json",
            data_files={
                "train": f"hf://datasets/{training.dataset}@"
                f"{training.revision}/MetaMathQA-395K.json"
            },
            split="train",
        )
        partitions, counts = metamathqa.prepare_examples(
            source,
            tokenizer,
            sample_size=training.sample_size,
            seed=training.seed,
            development_groups=training.development_groups,
            max_length=config["max_length"],
            excluded_questions=[row["question"] for row in held_out],
        )
    else:
        raise ValueError("supported training data: GSM8K or MetaMathQA")
    examples = DatasetDict(
        {
            "train": Dataset.from_list(partitions["train"]),
            "development": Dataset.from_list(evaluated["development"]),
        }
    )
    if "development" in partitions:
        examples["training_development"] = Dataset.from_list(partitions["development"])
    examples.save_to_disk(str(directory / "prepared"))
    metadata = {
        "inputs": _inputs(config, training, evaluation),
        "model_revision": config["model_revision"],
        "datasets": {
            "training": {**asdict(training), **counts},
            "evaluation": {
                **asdict(evaluation),
                "development_count": len(examples["development"]),
                "reserved_pilot_count": len(evaluated["pilot"]),
                "split_policy": "question-grouped-pilot500-development500-v1",
            },
        },
    }
    if "training_development" in examples:
        metadata["datasets"]["training"]["development"] = {
            "count": len(examples["training_development"])
        }
    # Dataset fingerprints already identify encoded contents; record one protocol identity.
    identity = {
        "inputs": metadata["inputs"],
        "splits": {name: rows._fingerprint for name, rows in examples.items()},
    }
    metadata["examples_sha256"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    write_json(directory / "prepared.json", metadata)
    return metadata


def load_prepared(config, directory, training, evaluation):
    """Return metadata and memory-mapped train/development Dataset splits."""
    metadata = read_json(directory / "prepared.json")
    if metadata["inputs"] != _inputs(config, training, evaluation):
        raise ValueError("training/evaluation dataset or preprocessing settings changed")
    return metadata, load_from_disk(str(directory / "prepared"))


def prepare_test(config, directory):
    """Encode the pinned official GSM8K test set on explicit test-stage access."""
    prepared = read_json(directory / "prepared.json")
    tokenizer_input = {key: config[key] for key in ("model", "model_revision")}
    if prepared["inputs"]["tokenizer"] != tokenizer_input:
        raise ValueError("prepared tokenizer settings changed")
    expected = {
        "tokenizer": tokenizer_input,
        "evaluation": prepared["inputs"]["evaluation"],
    }
    path = directory / "test-prepared.json"
    if path.exists():
        metadata = read_json(path)
        if metadata["inputs"] != expected:
            raise ValueError("official-test preparation settings changed")
        return load_from_disk(str(directory / "test")), metadata
    spec = prepared["inputs"]["evaluation"]
    tokenizer = load_tokenizer(config["model"], revision=config["model_revision"])
    source = load_dataset(
        "parquet",
        data_files={
            "test": f"hf://datasets/{spec['dataset']}@{spec['revision']}/"
            "main/test-00000-of-00001.parquet"
        },
        split="test",
    )
    if len(source) != 1319:
        raise ValueError("expected all 1,319 GSM8K test questions")
    rows = Dataset.from_list(
        [gsm8k.encode_example(tokenizer, {**row, "id": index}) for index, row in enumerate(source)]
    )
    if any(gsm8k.parse_answer(row["answer"]) is None for row in rows):
        raise ValueError("invalid test reference answer")
    rows.save_to_disk(str(directory / "test"))
    metadata = {"inputs": expected, "count": len(rows), "fingerprint": rows._fingerprint}
    write_json(path, metadata)
    return rows, metadata
