import copy
import json
import random

import numpy as np
import pytest
import torch
from support import saved_run, tiny_model, tiny_tokenizer

from dora_spectral import measurements as gsm8k_evaluation
from dora_spectral.adapters.model import attach
from dora_spectral.common.io import write_json
from dora_spectral.evaluation import evaluation_state
from dora_spectral.measurements.gsm8k import Measurements
from dora_spectral.training import Budget, BudgetExpired, latest_checkpoint, train


@pytest.fixture
def setup(monkeypatch):
    model = tiny_model()
    model, _ = attach(model, "D-R", rank=2, gamma=1, seed=2)
    rows = [
        {"id": 0, "input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
        {"id": 1, "input_ids": [2, 3, 4], "labels": [-100, 3, 4]},
    ]
    config = {
        "rank": 2,
        "gamma": 1,
        "learning_rate": 0.01,
        "batch_size": 2,
        "microbatch_size": 1,
        "epochs": 3,
        "warmup_fraction": 0.03,
        "pad_id": 0,
        "max_new_tokens": 8,
        "tracking": {"loss": {"steps": [0, 1, 2, "final"], "examples": 2}},
    }

    def generate(model, tokenizer, subset, config, directory, budget, device):
        predictions = [
            {"id": row["id"], "correct": True, "truncated": False, "parsed": "1"} for row in subset
        ]
        write_json(directory / "predictions.json", predictions)
        return {"accuracy": 100, "count": len(subset), "decoding": {"do_sample": False}}

    monkeypatch.setattr(gsm8k_evaluation, "evaluate_gsm8k", generate)
    return model, rows, config, {"condition": "D-R", "seed": 0}


def train_measured(model, tokenizer, rows, config, root, metadata):
    budget = Budget(1000)
    measurements = Measurements(
        loss_steps=(0, 1, 2, "final"), loss_examples=2, epoch_counts=(2, 2, 2)
    )
    steps, evaluate = gsm8k_evaluation.evaluation_callback(
        model,
        tokenizer,
        datasets={"gsm8k": rows},
        plan=measurements.plan(1, 3, rows),
        config=config,
        directory=root,
        budget=budget,
        device="cpu",
    )
    train(
        model,
        rows,
        config,
        0,
        3,
        root,
        budget,
        metadata,
        "cpu",
        evaluation_steps=steps,
        evaluate=evaluate,
        tokenizer=tokenizer,
    )


def test_measurements_leave_training_and_schedule_unchanged(setup, tmp_path, monkeypatch):
    model, rows, config, metadata = setup
    measured = copy.deepcopy(model)
    tokenizer = tiny_tokenizer()
    train(
        model,
        rows,
        config,
        0,
        3,
        tmp_path / "plain",
        Budget(1000),
        metadata,
        "cpu",
        tokenizer=tiny_tokenizer(),
    )
    optimizer_factory = torch.optim.AdamW
    optimizers = []

    def create_optimizer(*args, **kwargs):
        optimizer = optimizer_factory(*args, **kwargs)
        optimizers.append(optimizer)
        return optimizer

    monkeypatch.setattr(torch.optim, "AdamW", create_optimizer)
    root = tmp_path / "tracked"
    train_measured(measured, tokenizer, rows, config, root, metadata)
    for left, right in zip(model.parameters(), measured.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    plain = json.loads((tmp_path / "plain/trainer_state.json").read_text())["log_history"]
    tracked = json.loads((root / "trainer_state.json").read_text())["log_history"]
    assert [r["learning_rate"] for r in tracked if "loss" in r] == [
        r["learning_rate"] for r in plain if "loss" in r
    ]
    for step in range(4):
        record = json.loads(
            (root / f"measurements/gsm8k-development-loss/step-{step}/metrics.json").read_text()
        )
        assert record["cumulative_examples"] == step * 2
        assert record["cumulative_input_tokens"] == step * 7
        assert record["example_ids"] == [0, 1]
    assert tokenizer.padding_side == "right"
    assert len(optimizers) == 1
    plain_state = saved_run(tmp_path / "plain")
    tracked_state = saved_run(root)
    torch.testing.assert_close(plain_state["optimizer"], tracked_state["optimizer"], atol=0, rtol=0)


def test_evaluation_restores_state_even_on_error(setup):
    model, _, _, _ = setup
    model.train()
    model.config.use_cache = False
    tokenizer = tiny_tokenizer()
    torch_state, python_state, numpy_state = (
        torch.get_rng_state(),
        random.getstate(),
        np.random.get_state(),
    )
    with pytest.raises(BudgetExpired), evaluation_state(model, tokenizer):
        model.eval()
        model.config.use_cache = True
        tokenizer.padding_side = "left"
        torch.rand(5)
        random.random()
        np.random.rand(5)
        raise BudgetExpired()
    assert all(module.training for module in model.modules())
    assert model.config.use_cache is False and tokenizer.padding_side == "right"
    assert torch.equal(torch_state, torch.get_rng_state())
    assert python_state == random.getstate()
    np.testing.assert_equal(numpy_state, np.random.get_state())


@pytest.mark.parametrize("failure", [BudgetExpired, RuntimeError])
@pytest.mark.parametrize("interrupted_call", [1, 2, 3])
def test_resume_retries_measurement_without_repeating_updates(
    setup, tmp_path, monkeypatch, failure, interrupted_call
):
    model, rows, config, metadata = setup
    reference = copy.deepcopy(model)
    train(
        reference,
        rows,
        config,
        0,
        3,
        tmp_path / "plain",
        Budget(1000),
        metadata,
        "cpu",
        tokenizer=tiny_tokenizer(),
    )
    original = gsm8k_evaluation.answer_nll
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == interrupted_call:  # Fail at step 0, 1, or 2 after its checkpoint.
            torch.rand(5)
            raise failure()
        return original(*args, **kwargs)

    monkeypatch.setattr(gsm8k_evaluation, "answer_nll", interrupted)
    tokenizer = tiny_tokenizer()
    root = tmp_path / "resume"
    with pytest.raises(failure):
        train_measured(model, tokenizer, rows, config, root, metadata)
    interrupted_step = interrupted_call - 1
    checkpoint = latest_checkpoint(root)
    assert (saved_run(root)["step"] if checkpoint else 0) == interrupted_step
    assert not (
        root / f"measurements/gsm8k-development-loss/step-{interrupted_step}/metrics.json"
    ).exists()
    train_measured(model, tokenizer, rows, config, root, metadata)
    assert (
        len(
            [
                r
                for r in json.loads((root / "trainer_state.json").read_text())["log_history"]
                if "loss" in r
            ]
        )
        == 3
    )
    for left, right in zip(reference.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    (root / "measurements/gsm8k-development-loss/step-0/metrics.json").unlink()
    with pytest.raises(ValueError, match="missing gsm8k-development-loss"):
        train_measured(model, tokenizer, rows, config, root, metadata)
