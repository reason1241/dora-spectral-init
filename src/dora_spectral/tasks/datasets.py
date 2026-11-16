"""Independent training and GSM8K evaluation datasets with pinned cache identities."""

import hashlib
import json
import random
from dataclasses import asdict, dataclass

from dora_spectral.common.io import read_json, write_json
from dora_spectral.models import load_tokenizer
from dora_spectral.tasks import gsm8k_data, metamathqa


@dataclass(frozen=True)
class DatasetSpec:
    """Pinned split, training sample policy, and reserved development source groups."""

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


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def evaluation_config(config, evaluation):
    return dict(config, dataset=evaluation.dataset, dataset_revision=evaluation.revision)


def inputs(config, training, evaluation):
    return {
        "training": asdict(training),
        "evaluation": asdict(evaluation),
        "tokenizer": {key: config[key] for key in ("model", "model_revision")},
        "max_length": config["max_length"],
        "validation_examples": config["validation_examples"],
        "preprocessing": (
            "metamath-grouped-v2"
            if training.dataset == METAMATHQA.dataset
            else "question-answer-v1"
        ),
    }


def prepare(config, directory, training, evaluation):
    """Cache training rows and GSM8K evaluation splits; never load official test data."""
    if (directory / "prepared.json").exists():
        return load_prepared(config, directory, training, evaluation)[0]
    if (
        evaluation.dataset != GSM8K.dataset
        or evaluation.split != "train"
        or evaluation.sample_size
        or evaluation.development_groups
    ):
        raise ValueError("GSM8K development preparation requires its full training split")
    if training.split != "train" or (
        training.sample_size is not None and training.sample_size <= 0
    ):
        raise ValueError("use the training split and a positive sample size or None")
    eval_config = evaluation_config(config, evaluation)
    gsm8k_data.prepare(eval_config, directory / "evaluation")
    eval_metadata, evaluation_rows = gsm8k_data.load_prepared(eval_config, directory / "evaluation")
    if training.dataset == GSM8K.dataset:
        if training.revision == evaluation.revision:
            rows = evaluation_rows["train"]
        else:
            train_config = evaluation_config(config, training)
            gsm8k_data.prepare(train_config, directory / "training-source")
            _, source_rows = gsm8k_data.load_prepared(train_config, directory / "training-source")
            blocked = {
                metamathqa.question_key(row["question"])
                for row in evaluation_rows["pilot"] + evaluation_rows["development"]
            }
            rows = [
                row
                for row in source_rows["train"]
                if metamathqa.question_key(row["question"]) not in blocked
            ]
        if training.sample_size is not None:
            rows = random.Random(training.seed).sample(rows, training.sample_size)
        counts = {"count": len(rows)}
    elif training.dataset == METAMATHQA.dataset:
        from datasets import load_dataset

        dataset = load_dataset(
            "json",
            data_files={
                "train": f"hf://datasets/{training.dataset}@{training.revision}/MetaMathQA-395K.json"
            },
            split=training.split,
        )
        tokenizer = load_tokenizer(config["model"], revision=config["model_revision"])
        held_out = evaluation_rows["pilot"] + evaluation_rows["development"]
        partitions, counts = metamathqa.prepare_examples(
            dataset,
            tokenizer,
            sample_size=training.sample_size,
            seed=training.seed,
            development_groups=training.development_groups,
            max_length=config["max_length"],
            excluded_questions=[row["question"] for row in held_out],
        )
        rows = partitions["train"]
        write_json(directory / "training-development.json", partitions["development"])
    else:
        raise ValueError("supported training data: GSM8K or MetaMathQA")
    write_json(directory / "training.json", rows)
    metadata = {
        "inputs": inputs(config, training, evaluation),
        "model_revision": config["model_revision"],
        "datasets": {
            "training": {
                **asdict(training),
                **counts,
                "sha256": hashlib.sha256((directory / "training.json").read_bytes()).hexdigest(),
                "selected_ids_sha256": fingerprint([row["id"] for row in rows]),
                "overlap_policy": (
                    "exclude normalized pilot/development original_question and query"
                    if training.dataset == METAMATHQA.dataset
                    else "GSM8K grouped training split; exclude evaluation questions"
                ),
            },
            "evaluation": {
                **asdict(evaluation),
                "sha256": eval_metadata["examples_sha256"],
                "pilot_ids": [row["id"] for row in evaluation_rows["pilot"]],
                "development_ids": [row["id"] for row in evaluation_rows["development"]],
            },
        },
    }
    if training.dataset == METAMATHQA.dataset:
        development = partitions["development"]
        metadata["datasets"]["training"]["development"] = {
            "count": len(development),
            "sha256": hashlib.sha256(
                (directory / "training-development.json").read_bytes()
            ).hexdigest(),
            "selected_ids_sha256": fingerprint([row["id"] for row in development]),
            "source_groups_sha256": fingerprint(
                sorted({metamathqa.question_key(row["original_question"]) for row in development})
            ),
        }
        metadata["datasets"]["training"]["source_groups_sha256"] = fingerprint(
            sorted({metamathqa.question_key(row["original_question"]) for row in rows})
        )
    metadata["examples_sha256"] = fingerprint(metadata["datasets"])
    write_json(directory / "prepared.json", metadata)
    return metadata


def load_prepared(config, directory, training, evaluation):
    """Return (metadata, examples) with tokenized train and GSM8K pilot/development.

    MetaMathQA also supplies training_development for held-out same-source loss.
    """
    metadata = read_json(directory / "prepared.json")
    if metadata["inputs"] != inputs(config, training, evaluation):
        raise ValueError("training/evaluation dataset or preprocessing settings changed")
    if (
        hashlib.sha256((directory / "training.json").read_bytes()).hexdigest()
        != metadata["datasets"]["training"]["sha256"]
    ):
        raise ValueError("training-data checksum mismatch")
    _, evaluated = gsm8k_data.load_prepared(
        evaluation_config(config, evaluation), directory / "evaluation"
    )
    if (
        hashlib.sha256((directory / "evaluation/examples.json").read_bytes()).hexdigest()
        != metadata["datasets"]["evaluation"]["sha256"]
    ):
        raise ValueError("evaluation-data checksum mismatch")
    if fingerprint(metadata["datasets"]) != metadata["examples_sha256"]:
        raise ValueError("dataset identity checksum mismatch")
    examples = {
        "train": read_json(directory / "training.json"),
        "pilot": evaluated["pilot"],
        "development": evaluated["development"],
    }
    if training.dataset == METAMATHQA.dataset:
        path = directory / "training-development.json"
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != metadata["datasets"]["training"]["development"]["sha256"]
        ):
            raise ValueError("training-development checksum mismatch")
        examples["training_development"] = read_json(path)
    return metadata, examples


def prepare_test(config, directory):
    """Load official GSM8K test data using the recorded evaluation dataset revision."""
    metadata = read_json(directory / "prepared.json")
    evaluation = DatasetSpec(
        **{key: metadata["inputs"]["evaluation"][key] for key in DatasetSpec.__dataclass_fields__}
    )
    return gsm8k_data.prepare_test(evaluation_config(config, evaluation), directory / "evaluation")
