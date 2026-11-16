"""Prepare and cache pinned GSM8K training and test examples."""

import hashlib
import json

from dora_spectral.engine.training import write_json
from dora_spectral.tasks.gsm8k import encode_example, parse_answer, prepare_examples


def prepare(config, directory):
    """CPU-only downloads/preprocessing; official test is never loaded."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    directory.mkdir(parents=True, exist_ok=True)
    protocol_path = directory / "prepared.json"
    if protocol_path.exists():
        return load_prepared(config, directory)[0]
    model_revision = config["model_revision"]
    dataset_revision = config["dataset_revision"]
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=model_revision)
    dataset = load_dataset(
        "parquet",
        data_files={
            "train": f"hf://datasets/{config['dataset']}@"
            f"{dataset_revision}/main/train-00000-of-00001.parquet"
        },
        split="train",
    )
    data = prepare_examples(
        dataset,
        tokenizer,
        max_length=config["max_length"],
        validation_examples=config["validation_examples"],
    )
    encoded = data.examples
    encoded_path = directory / "examples.json"
    write_json(encoded_path, encoded)
    saved = {
        "config": config,
        "model_revision": model_revision,
        "dataset_revision": dataset_revision,
        **data.metadata,
        "examples_sha256": hashlib.sha256(encoded_path.read_bytes()).hexdigest(),
    }
    write_json(protocol_path, saved)
    return saved


def load_prepared(config, directory):
    prepared = json.loads((directory / "prepared.json").read_text())
    encoded_path = directory / "examples.json"
    if hashlib.sha256(encoded_path.read_bytes()).hexdigest() != prepared["examples_sha256"]:
        raise ValueError("prepared-data checksum mismatch")
    for key in ("model", "dataset", "max_length", "validation_examples"):
        if key not in config and key not in prepared["config"]:
            continue
        if config[key] != prepared["config"][key]:
            raise ValueError(f"prepared-data configuration mismatch: {key}")
    for key in ("model_revision", "dataset_revision"):
        if config[key] != prepared[key]:
            raise ValueError(f"prepared-data revision mismatch: {key}")
    return prepared, json.loads(encoded_path.read_text())


def prepare_test(config, directory):
    """Load every official-test question after the experiment permits test access."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    path, metadata_path = directory / "test-examples.json", directory / "test-prepared.json"
    expected = {
        key: config[key] for key in ("model", "model_revision", "dataset", "dataset_revision")
    }
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if (
            metadata["revisions"] != expected
            or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]
        ):
            raise ValueError("official-test preparation provenance mismatch")
        return json.loads(path.read_text()), metadata
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["model_revision"])
    dataset = load_dataset(
        "parquet",
        data_files={
            "test": f"hf://datasets/{config['dataset']}@"
            f"{config['dataset_revision']}/main/test-00000-of-00001.parquet"
        },
        split="test",
    )
    if len(dataset) != 1319:
        raise ValueError("expected all 1,319 GSM8K test questions")
    rows = [encode_example(tokenizer, {**row, "id": index}) for index, row in enumerate(dataset)]
    if any(parse_answer(row["answer"]) is None for row in rows):
        raise ValueError("invalid test reference answer")
    write_json(path, rows)
    metadata = {
        "revisions": expected,
        "count": len(rows),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    write_json(metadata_path, metadata)
    return rows, metadata
