import hashlib
from dataclasses import replace

import pytest

from dora_spectral.common.io import write_json
from dora_spectral.tasks import datasets, metamathqa
from dora_spectral.tasks.gsm8k import encode_example
from dora_spectral.workflows.records import run_metadata


class Tokenizer:
    padding_side = "right"
    eos_token_id = 999

    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]


def meta_rows():
    return [
        {
            "query": f"question {i}",
            "original_question": f"source {i}",
            "response": f"reasoning\nThe answer is: {i}",
        }
        for i in range(30)
    ]


def test_metamath_sampling_masking_overlap_and_length():
    rows = meta_rows()
    rows[0]["original_question"] = "  HELD\nOUT "
    rows[1]["query"] = "held out"
    rows[2]["response"] = "long" * 1000
    first, counts = metamathqa.prepare_examples(
        rows,
        Tokenizer(),
        sample_size=None,
        seed=42,
        max_length=200,
        excluded_questions=["held out"],
        development_groups=0,
    )
    again, _ = metamathqa.prepare_examples(
        rows,
        Tokenizer(),
        sample_size=None,
        seed=42,
        max_length=200,
        excluded_questions=["held out"],
        development_groups=0,
    )
    assert first == again
    first = first["train"]
    assert len(first) == 27
    assert {row["id"] for row in first} == set(range(3, 30))
    assert counts["overlap_excluded"] == 2
    assert counts["length_excluded_before_sample_completion"] == 1
    row = first[0]
    assert row["answer"].endswith(f"#### {row['id']}")
    prefix_length = len(f"Question: {row['question']}\nAnswer:")
    assert row["labels"][:prefix_length] == [-100] * prefix_length
    assert row["labels"][prefix_length:] == row["input_ids"][prefix_length:]
    assert row["labels"][-1] == 999
    other, _ = metamathqa.prepare_examples(
        rows,
        Tokenizer(),
        sample_size=None,
        seed=43,
        max_length=200,
        excluded_questions=["held out"],
        development_groups=0,
    )
    assert [r["id"] for r in first] != [r["id"] for r in other["train"]]
    with pytest.raises(ValueError, match="not enough"):
        metamathqa.prepare_examples(
            rows,
            Tokenizer(),
            sample_size=28,
            seed=42,
            max_length=200,
            excluded_questions=["held out"],
            development_groups=0,
        )


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    from datasets import Dataset

    config = {
        "model": "tiny",
        "model_revision": "tokenizer-revision",
        "max_length": 200,
        "validation_examples": 500,
    }
    calls = []

    def gsm_prepare(config, directory):
        rows = {
            "train": [{"id": i, "question": f"gsm {i}", "answer": "#### 4"} for i in range(10)],
            "pilot": [{"id": 10, "question": "source 0", "answer": "#### 4"}],
            "development": [{"id": 11, "question": "source 1", "answer": "#### 4"}],
        }
        rows = {
            key: [encode_example(Tokenizer(), row) for row in value] for key, value in rows.items()
        }
        write_json(directory / "examples.json", rows)
        write_json(
            directory / "prepared.json",
            {
                "config": config,
                "model_revision": config["model_revision"],
                "dataset_revision": config["dataset_revision"],
                "examples_sha256": hashlib.sha256(
                    (directory / "examples.json").read_bytes()
                ).hexdigest(),
            },
        )

    def load(*args, **kwargs):
        calls.append((args, kwargs))
        return Dataset.from_list(meta_rows())

    monkeypatch.setattr(datasets.gsm8k_data, "prepare", gsm_prepare)
    monkeypatch.setattr("datasets.load_dataset", load)
    monkeypatch.setattr(datasets, "load_tokenizer", lambda *a, **k: Tokenizer())
    source = replace(datasets.METAMATHQA, sample_size=5, development_groups=3)
    datasets.prepare(config, tmp_path, source, datasets.GSM8K)
    return config, tmp_path, source, calls


def test_separate_sources_cache_identity_and_no_test_loading(prepared, monkeypatch):
    config, root, training, calls = prepared
    metadata, rows = datasets.load_prepared(config, root, training, datasets.GSM8K)
    assert len(rows["train"]) == 5
    assert {row["id"] for row in rows["train"]}.isdisjoint({0, 1})
    assert rows["development"][0]["question"] == "source 1"
    assert metadata["datasets"]["training"]["dataset"] == "meta-math/MetaMathQA"
    assert metadata["datasets"]["evaluation"]["dataset"] == "openai/gsm8k"
    assert len(calls) == 1 and calls[0][1]["split"] == "train"
    assert training.revision in calls[0][1]["data_files"]["train"]
    assert not (root / "evaluation/test-examples.json").exists()
    datasets.prepare(config, root, training, datasets.GSM8K)
    assert len(calls) == 1
    for changed in (
        replace(training, seed=1),
        replace(training, sample_size=4),
        replace(training, revision="different-revision"),
        replace(training, development_groups=4),
    ):
        with pytest.raises(ValueError, match="settings changed"):
            datasets.load_prepared(config, root, changed, datasets.GSM8K)
    with pytest.raises(ValueError, match="settings changed"):
        datasets.load_prepared(config, root, training, replace(datasets.GSM8K, revision="other"))
    with pytest.raises(ValueError, match="settings changed"):
        datasets.load_prepared(
            dict(config, model_revision="new-tokenizer"), root, training, datasets.GSM8K
        )
    monkeypatch.setattr("dora_spectral.workflows.records.runtime_versions", lambda: {})
    assert len(rows["training_development"]) == 3
    assert metadata["datasets"]["training"]["development"]["count"] == 3
    assert {metamathqa.question_key(row["original_question"]) for row in rows["train"]}.isdisjoint(
        {metamathqa.question_key(row["original_question"]) for row in rows["training_development"]}
    )
    record = run_metadata(config, "A-S", 101, metadata)
    assert record["datasets"] == metadata["datasets"]
    assert record["data_sha256"] == metadata["examples_sha256"]
    path = root / "training.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="training-data checksum"):
        datasets.load_prepared(config, root, training, datasets.GSM8K)


def test_test_preparation_uses_evaluation_revision(prepared, monkeypatch):
    config, root, training, _ = prepared
    seen = []
    monkeypatch.setattr(datasets.gsm8k_data, "prepare_test", lambda c, p: seen.append((c, p)))
    datasets.prepare_test(config, root)
    assert seen[0][0]["dataset"] == datasets.GSM8K.dataset
    assert seen[0][0]["dataset_revision"] == datasets.GSM8K.revision
    assert seen[0][1] == root / "evaluation"


def test_gsm_training_keeps_original_split_and_can_sample(prepared, tmp_path):
    config, _, _, _ = prepared
    root = tmp_path / "gsm"
    datasets.prepare(config, root, datasets.GSM8K, datasets.GSM8K)
    _, rows = datasets.load_prepared(config, root, datasets.GSM8K, datasets.GSM8K)
    assert [row["id"] for row in rows["train"]] == list(range(10))
    source = replace(datasets.GSM8K, sample_size=3, seed=7)
    root = tmp_path / "sample"
    datasets.prepare(config, root, source, datasets.GSM8K)
    _, sampled = datasets.load_prepared(config, root, source, datasets.GSM8K)
    assert len(sampled["train"]) == 3
    assert sampled["development"] == rows["development"]


def test_mixed_data_runs_real_training_and_gsm_callback(prepared, tmp_path, monkeypatch):
    import torch
    from test_training import tiny_model

    from dora_spectral.adapters.model import attach
    from dora_spectral.engine.training import Budget
    from dora_spectral.workflows import gsm8k_evaluation, records
    from dora_spectral.workflows.runs import Measurements, RunSpec, train_run
    from experiments import rank_sensitivity as experiment

    config, root, source, _ = prepared
    metadata, examples = datasets.load_prepared(config, root, source, datasets.GSM8K)
    settings = replace(
        experiment.SETTINGS, batch_size=2, microbatch_size=1, epochs=1, diagnostics=False
    )
    spec = RunSpec(2, 101, "D-R", 1e-4, 1)
    runtime = dict(settings.config(spec), pad_id=0)
    model = tiny_model()
    model.resize_token_embeddings(1000)
    attach(model, spec.condition, spec.rank, spec.gamma, spec.seed)
    budget = Budget(1000)
    output = tmp_path / "mixed-run"
    evaluated = []

    def generate(model, tokenizer, rows, config, directory, budget, device):
        evaluated.extend(row["question"] for row in rows)
        write_json(
            directory / "predictions.json", [{"id": row["id"], "correct": False} for row in rows]
        )
        return {"count": len(rows), "accuracy": 0, "seconds": 0}

    monkeypatch.setattr(gsm8k_evaluation, "evaluate_gsm8k", generate)
    monkeypatch.setattr(records, "export_run", lambda *a: output)
    monkeypatch.setattr(records, "environment", lambda: {})
    steps, evaluator = gsm8k_evaluation.development_evaluator(
        model,
        Tokenizer(),
        examples["train"],
        examples["development"],
        config=runtime,
        measurements=Measurements(loss_steps=(0, "final"), loss_examples=1, epoch_counts=(1,)),
        directory=output,
        budget=budget,
        device="cpu",
    )
    record = run_metadata(runtime, spec.condition, spec.seed, metadata)
    result = train_run(
        model,
        examples["train"],
        spec=spec,
        settings=settings,
        pad_id=0,
        directory=output,
        budget=budget,
        metadata=record,
        evaluate=evaluator,
        evaluation_steps=steps,
        device="cpu",
    )
    assert result.completed and result.completed_steps == 3
    assert evaluated == ["source 1"]
    from dora_spectral.evaluation import answer_nll

    nll = answer_nll(model, examples["training_development"], runtime, Budget(1000), "cpu")
    assert torch.isfinite(torch.tensor(nll))
    checkpoint = torch.load(result.checkpoint, map_location="cpu", weights_only=False)
    assert checkpoint["metadata"]["datasets"]["training"]["count"] == 5
    assert checkpoint["metadata"]["datasets"]["evaluation"]["dataset"] == "openai/gsm8k"
    with pytest.raises(ValueError, match="different experiment"):
        train_run(
            model,
            examples["train"],
            spec=spec,
            settings=settings,
            pad_id=0,
            directory=output,
            budget=Budget(1000),
            metadata=dict(record, data_sha256="changed-evaluation-data"),
            device="cpu",
        )


def test_gpu_validation_receives_both_prepared_sources(prepared, tmp_path, monkeypatch):
    from dora_spectral.engine.training import Budget
    from dora_spectral.workflows import execution, validation

    config, root, source, _ = prepared
    combined = datasets.load_prepared(config, root, source, datasets.GSM8K)
    seen = []

    def validate(args, config, *, budget, prepared_data):
        assert args.overfit_steps == 300
        seen.append(prepared_data)
        write_json(args.directory / "validation.json", {"passed": True})
        return 0

    monkeypatch.setattr(validation, "validate", validate)
    execution.validate_rank(
        tmp_path / "rank",
        root,
        config,
        lambda: Budget(1000),
        tmp_path / "reports",
        prepared_data=combined,
        overfit_steps=300,
    )
    assert seen[0] is combined
    assert len(seen[0][1]["train"]) == 5
    assert seen[0][1]["development"][0]["question"] == "source 1"


def test_grouped_development_is_stable_and_sampling_only_changes_training():
    rows = [
        {
            "query": f"variant {group}-{variant}",
            "response": "work\nThe answer is: 4",
            "original_question": f"source {group}" if variant == 0 else f" SOURCE  {group} ",
        }
        for group in range(12)
        for variant in range(3)
    ]
    rows[3]["query"] = "held out"
    options = dict(
        tokenizer=Tokenizer(),
        seed=42,
        max_length=200,
        development_groups=3,
        excluded_questions=["source 0", "held out"],
    )
    first, counts = metamathqa.prepare_examples(rows, sample_size=5, **options)
    repeated, _ = metamathqa.prepare_examples(rows, sample_size=5, **options)
    larger, _ = metamathqa.prepare_examples(rows, sample_size=8, **options)
    complete, _ = metamathqa.prepare_examples(rows, sample_size=None, **options)
    assert first == repeated
    assert first["development"] == larger["development"] == complete["development"]
    assert len(first["train"]) == 5 and len(larger["train"]) == 8
    assert len(first["development"]) == 9
    assert counts["overlap_excluded"] == 6
    group_ids = {
        name: {metamathqa.question_key(r["original_question"]) for r in values}
        for name, values in complete.items()
    }
    assert group_ids["train"].isdisjoint(group_ids["development"])
    assert len(group_ids["development"]) == 3 and len(group_ids["train"]) == 7
    assert set(r["id"] for split in complete.values() for r in split) == set(range(6, 36))

    long_id = first["development"][0]["id"]
    rows[long_id]["response"] = "long" * 1000
    filtered, counts = metamathqa.prepare_examples(rows, sample_size=5, **options)
    assert counts["development_length_excluded"] == 1
    assert long_id not in {r["id"] for r in filtered["development"]}
    assert group_ids["development"].isdisjoint(
        {metamathqa.question_key(r["original_question"]) for r in filtered["train"]}
    )


def test_training_development_cache_is_verified(prepared):
    config, root, training, _ = prepared
    metadata, examples = datasets.load_prepared(config, root, training, datasets.GSM8K)
    assert metadata["datasets"]["training"]["development"][
        "selected_ids_sha256"
    ] == datasets.fingerprint([row["id"] for row in examples["training_development"]])
    (root / "training-development.json").write_text("[]")
    with pytest.raises(ValueError, match="training-development checksum"):
        datasets.load_prepared(config, root, training, datasets.GSM8K)


def test_development_requires_remaining_training_groups():
    with pytest.raises(ValueError, match="source groups"):
        metamathqa.prepare_examples(
            meta_rows(), Tokenizer(), sample_size=1, seed=42, max_length=200, development_groups=30
        )
