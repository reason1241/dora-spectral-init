"""Regression checks for extracted GSM8K preparation, without downloads."""

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from dora_spectral.tasks.gsm8k import encode_example, prepare_examples, split_examples


def tokenizer():
    backend = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "[EOS]": 1, "Question": 2, "Answer": 3, ":": 4, "1": 5, "####": 6},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        model_input_names=["input_ids", "attention_mask"],
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="[EOS]",
        pad_token="[EOS]",
    )


def test_preparation_preserves_existing_split_encoding_and_filtering():
    rows = [{"question": f"question {i}", "answer": "#### 1"} for i in range(1040)]
    tok = tokenizer()
    partitions = split_examples(rows)
    assert {key: [r["id"] for r in values[:4]] for key, values in partitions.items()} == {
        "pilot": [174, 784, 535, 606],
        "development": [161, 103, 979, 1002],
        "train": [426, 176, 875, 866],
    }
    long_id = partitions["train"][0]["id"]
    rows[long_id]["answer"] = "1 " * 100 + "#### 1"
    partitions = split_examples(rows)
    expected = {
        key: [encode_example(tok, row) for row in values] for key, values in partitions.items()
    }
    excluded = [r["id"] for r in expected["train"] if len(r["input_ids"]) > 32]
    expected["train"] = [r for r in expected["train"] if len(r["input_ids"]) <= 32]
    actual = prepare_examples(rows, tok, max_length=32)
    assert actual.examples == expected
    assert actual.metadata["excluded_training_ids"] == excluded == [long_id]
    assert actual.metadata["split_ids"] == {
        key: [row["id"] for row in values] for key, values in partitions.items()
    }

