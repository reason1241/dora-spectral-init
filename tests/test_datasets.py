from dataclasses import replace

import pytest

from dora_spectral.common.io import read_json
from dora_spectral.data import datasets, metamathqa
from dora_spectral.data.gsm8k import encode_example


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

    def gsm_examples(spec, tokenizer, config):
        rows = {
            "train": [{"id": i, "question": f"gsm {i}", "answer": "#### 4"} for i in range(10)],
            "pilot": [{"id": 10, "question": "source 0", "answer": "#### 4"}],
            "development": [{"id": 11, "question": "source 1", "answer": "#### 4"}],
        }
        if spec.revision == "another-gsm-revision":
            rows["train"][0]["question"] = " SOURCE  1 "
        return {
            name: [encode_example(tokenizer, row) for row in split] for name, split in rows.items()
        }

    def load(*args, **kwargs):
        calls.append((args, kwargs))
        return Dataset.from_list(meta_rows())

    monkeypatch.setattr(datasets, "_gsm_examples", gsm_examples)
    monkeypatch.setattr(datasets, "load_dataset", load)
    monkeypatch.setattr(datasets, "load_tokenizer", lambda *a, **k: Tokenizer())
    source = replace(datasets.METAMATHQA, sample_size=5, development_groups=3)
    datasets.prepare(config, tmp_path, source, datasets.GSM8K)
    return config, tmp_path, source, calls


def test_arrow_cache_preserves_separate_sources_and_loads_no_official_test(prepared):
    from datasets import Dataset

    config, root, training, calls = prepared
    metadata, rows = datasets.load_prepared(config, root, training, datasets.GSM8K)
    assert isinstance(rows["train"], Dataset)
    assert set(rows) == {"train", "development", "training_development"}
    assert len(rows["train"]) == 5
    assert set(rows["train"]["id"]).isdisjoint({0, 1})
    assert rows["development"][0]["question"] == "source 1"
    assert metadata["datasets"]["training"]["dataset"] == "meta-math/MetaMathQA"
    assert metadata["datasets"]["evaluation"]["dataset"] == "openai/gsm8k"
    assert metadata["datasets"]["evaluation"]["reserved_pilot_count"] == 1
    assert len(calls) == 1 and calls[0][1]["split"] == "train"
    assert training.revision in calls[0][1]["data_files"]["train"]
    assert not (root / "test").exists()
    assert list((root / "prepared").rglob("*.arrow"))
    assert not (root / "training.json").exists()
    assert not (root / "evaluation/examples.json").exists()
    assert datasets.prepare(config, root, training, datasets.GSM8K) == metadata
    assert len(calls) == 1
    _, again = datasets.load_prepared(config, root, training, datasets.GSM8K)
    assert rows["train"].to_list() == again["train"].to_list()
    assert len(rows["training_development"]) == 3
    train_groups = {metamathqa.question_key(row["original_question"]) for row in rows["train"]}
    development_groups = {
        metamathqa.question_key(row["original_question"]) for row in rows["training_development"]
    }
    assert train_groups.isdisjoint(development_groups)
    assert metadata["datasets"]["training"]["development"]["count"] == 3


def test_cache_rejects_changed_scientific_inputs(prepared):
    config, root, training, _ = prepared
    for changed in (
        replace(training, seed=1),
        replace(training, sample_size=4),
        replace(training, revision="other"),
        replace(training, development_groups=4),
    ):
        with pytest.raises(ValueError, match="settings changed"):
            datasets.load_prepared(config, root, changed, datasets.GSM8K)
    with pytest.raises(ValueError, match="settings changed"):
        datasets.load_prepared(config, root, training, replace(datasets.GSM8K, revision="other"))
    with pytest.raises(ValueError, match="settings changed"):
        datasets.load_prepared(dict(config, model_revision="new"), root, training, datasets.GSM8K)


def test_gsm_training_keeps_membership_samples_and_excludes_changed_source_overlap(
    prepared, tmp_path
):
    config, _, _, _ = prepared
    root = tmp_path / "gsm"
    datasets.prepare(config, root, datasets.GSM8K, datasets.GSM8K)
    _, rows = datasets.load_prepared(config, root, datasets.GSM8K, datasets.GSM8K)
    assert list(rows["train"]["id"]) == list(range(10))
    source = replace(datasets.GSM8K, sample_size=3, seed=7)
    sampled_root = tmp_path / "sample"
    datasets.prepare(config, sampled_root, source, datasets.GSM8K)
    _, sampled = datasets.load_prepared(config, sampled_root, source, datasets.GSM8K)
    assert len(sampled["train"]) == 3
    assert sampled["development"].to_list() == rows["development"].to_list()
    changed = replace(datasets.GSM8K, revision="another-gsm-revision")
    changed_root = tmp_path / "changed"
    datasets.prepare(config, changed_root, changed, datasets.GSM8K)
    _, changed_rows = datasets.load_prepared(config, changed_root, changed, datasets.GSM8K)
    assert 0 not in changed_rows["train"]["id"]


def test_official_test_is_explicit_pinned_complete_and_cached(prepared, monkeypatch):
    from datasets import Dataset

    config, root, _, _ = prepared
    calls = []

    def load(*args, **kwargs):
        calls.append(kwargs)
        return Dataset.from_list([{"question": f"q{i}", "answer": "#### 4"} for i in range(1319)])

    monkeypatch.setattr(datasets, "load_dataset", load)
    rows, metadata = datasets.prepare_test(config, root)
    assert isinstance(rows, Dataset)
    assert list(rows["id"]) == list(range(1319))
    assert metadata["count"] == 1319
    assert calls[0]["split"] == "test"
    assert datasets.GSM8K.revision in calls[0]["data_files"]["test"]
    loaded, again = datasets.prepare_test(config, root)
    assert len(calls) == 1 and metadata == again
    assert loaded.to_list() == rows.to_list()
    assert read_json(root / "test-prepared.json") == metadata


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


def test_development_requires_remaining_training_groups():
    with pytest.raises(ValueError, match="source groups"):
        metamathqa.prepare_examples(
            meta_rows(), Tokenizer(), sample_size=1, seed=42, max_length=200, development_groups=30
        )
