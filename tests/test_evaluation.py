"""Generic generation has no task fields or answer-format assumptions."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BatchEncoding

from dora_spectral.engine.training import Budget
from dora_spectral.evaluation import generate_responses
from dora_spectral.tasks.gsm8k import encode_example, prompt, score_predictions


class Generator(torch.nn.Module):
    def __init__(self, fail):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.dropout = torch.nn.Dropout()
        self.config = SimpleNamespace(use_cache=False)
        self.fail = fail

    def generate(self, input_ids, **kwargs):
        assert not self.training and self.config.use_cache
        torch.rand(1)
        random.random()
        np.random.rand()
        if self.fail:
            raise RuntimeError("generation failed")
        return torch.tensor([[7, 8, 9, 1], [7, 8, 9, 9]])


class Tokenizer:
    eos_token_id = 1
    pad_token_id = 1
    padding_side = "right"

    def __call__(self, prompts, **kwargs):
        assert prompts == ["Translate hello", "Complete this sentence"]
        assert self.padding_side == "left"
        return BatchEncoding({"input_ids": torch.tensor([[7, 8], [7, 8]])})

    def decode(self, tokens, **kwargs):
        return "bonjour" if len(tokens) == 1 else "unfinished"


@pytest.mark.parametrize("fail", [False, True])
def test_generic_generation_restores_state_even_on_failure(fail):
    model, tokenizer = Generator(fail), Tokenizer()
    model.train()
    model.dropout.eval()  # Preserve individual module modes, not only the root flag.
    rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
    if fail:
        with pytest.raises(RuntimeError, match="generation failed"):
            generate_responses(
                model,
                tokenizer,
                ["Translate hello", "Complete this sentence"],
                max_new_tokens=2,
                budget=Budget(1000),
                device="cpu",
            )
    else:
        result = generate_responses(
            model,
            tokenizer,
            ["Translate hello", "Complete this sentence"],
            max_new_tokens=2,
            budget=Budget(1000),
            device="cpu",
        )
        assert result == [
            {"text": "bonjour", "truncated": False, "generated_tokens": 1},
            {"text": "unfinished", "truncated": True, "generated_tokens": 2},
        ]
    assert model.training and not model.dropout.training
    assert model.config.use_cache is False and tokenizer.padding_side == "right"
    assert torch.equal(torch.get_rng_state(), rng[0])
    assert random.getstate() == rng[1]
    np.testing.assert_equal(np.random.get_state(), rng[2])


def test_gsm8k_formatting_masking_and_prediction_contract():
    class CharacterTokenizer:
        eos_token_id = 999

        def encode(self, text, **kwargs):
            return list(map(ord, text))

    row = {"id": 7, "question": "2+2?", "answer": "<<2+2=4>>4\n#### 4"}
    prefix = "Question: 2+2?\nAnswer:"
    target = list(map(ord, " 4\n#### 4")) + [999]
    assert prompt(row["question"]) == prefix
    encoded = encode_example(CharacterTokenizer(), row)
    assert encoded["input_ids"] == list(map(ord, prefix)) + target
    assert encoded["labels"] == [-100] * len(prefix) + target
    responses = [{"text": "#### 4.0", "truncated": False, "generated_tokens": 4}]
    prediction = score_predictions([row], responses)[0]
    assert prediction["id"] == 7
    assert prediction["parsed"] == prediction["reference_answer"] == "4"
    assert prediction["correct"] is True
    responses[0]["truncated"] = True
    assert score_predictions([row], responses)[0]["correct"] is False
