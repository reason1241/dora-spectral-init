import copy
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_training import tiny_model

from dora_spectral.adapters.model import attach
from dora_spectral.engine import tracking
from dora_spectral.engine.training import Budget, BudgetExpired, train, write_json
from dora_spectral.workflows import gsm8k_evaluation
from dora_spectral.workflows.runs import Measurements


@pytest.fixture
def setup(monkeypatch):
    model = tiny_model()
    attach(model, "D-R", rank=2, gamma=1, seed=2)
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
        return {"accuracy": 100, "count": len(subset), "seconds": 1}

    monkeypatch.setattr(gsm8k_evaluation, "evaluate_gsm8k", generate)
    return model, rows, config, {"condition": "D-R", "seed": 0}


def train_measured(model, tokenizer, rows, config, root, metadata):
    budget = Budget(1000)
    steps, evaluate = gsm8k_evaluation.development_evaluator(
        model,
        tokenizer,
        rows,
        rows,
        config=config,
        measurements=Measurements(
            loss_steps=(0, 1, 2, "final"), loss_examples=2, epoch_counts=(2, 2, 2)
        ),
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
    )


def test_measurements_leave_training_and_schedule_unchanged(setup, tmp_path, monkeypatch):
    model, rows, config, metadata = setup
    measured = copy.deepcopy(model)
    tokenizer = SimpleNamespace(padding_side="right")
    train(model, rows, config, 0, 3, tmp_path / "plain", Budget(1000), metadata, "cpu")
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
    plain = [
        json.loads(line) for line in (tmp_path / "plain/training.jsonl").read_text().splitlines()
    ]
    tracked = [json.loads(line) for line in (root / "training.jsonl").read_text().splitlines()]
    assert [r["lr"] for r in tracked] == [r["lr"] for r in plain]
    for step in range(4):
        record = json.loads((root / f"tracking/step-{step}/loss.json").read_text())
        assert record["cumulative_examples"] == step * 2
        assert record["cumulative_supervised_tokens"] == step * 4
        assert record["example_ids"] == [0, 1]
    assert tokenizer.padding_side == "right"
    assert len(optimizers) == 1
    plain_state = torch.load(tmp_path / "plain/checkpoint.pt", weights_only=False)
    tracked_state = torch.load(root / "checkpoint.pt", weights_only=False)
    torch.testing.assert_close(plain_state["optimizer"], tracked_state["optimizer"], atol=0, rtol=0)


def test_evaluation_restores_state_even_on_error(setup):
    model, _, _, _ = setup
    model.train()
    model.config.use_cache = False
    tokenizer = SimpleNamespace(padding_side="right")
    torch_state, python_state, numpy_state = (
        torch.get_rng_state(),
        random.getstate(),
        np.random.get_state(),
    )
    with pytest.raises(BudgetExpired), tracking.evaluation_state(model, tokenizer):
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
    train(reference, rows, config, 0, 3, tmp_path / "plain", Budget(1000), metadata, "cpu")
    original = tracking.answer_nll
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == interrupted_call:  # Fail at step 0, 1, or 2 after its checkpoint.
            torch.rand(5)
            raise failure()
        return original(*args, **kwargs)

    monkeypatch.setattr(tracking, "answer_nll", interrupted)
    monkeypatch.setattr(gsm8k_evaluation, "answer_nll", interrupted)
    tokenizer = SimpleNamespace(padding_side="right")
    root = tmp_path / "resume"
    with pytest.raises(failure):
        train_measured(model, tokenizer, rows, config, root, metadata)
    interrupted_step = interrupted_call - 1
    checkpoint = torch.load(root / "checkpoint.pt", weights_only=False)
    assert checkpoint["step"] == interrupted_step
    assert not (root / f"tracking/step-{interrupted_step}/loss.json").exists()
    train_measured(model, tokenizer, rows, config, root, metadata)
    assert len((root / "training.jsonl").read_text().splitlines()) == 3
    for left, right in zip(reference.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    (root / "tracking/step-0/loss.json").unlink()
    with pytest.raises(ValueError, match="missing loss measurement"):
        train_measured(model, tokenizer, rows, config, root, metadata)


def test_endpoint_reuses_predictions_and_loss(setup, tmp_path, monkeypatch):
    model, rows, config, _ = setup
    tokenizer = SimpleNamespace(padding_side="right")
    schedule = {name: {"steps": [3], "examples": 2} for name in ("accuracy", "loss")}
    predictions = [
        {"id": i, "correct": bool(i), "truncated": False, "parsed": "1"} for i in range(2)
    ]

    def unexpected(*args, **kwargs):
        pytest.fail("endpoint should reuse its evaluation")

    monkeypatch.setattr(tracking, "evaluate", unexpected)
    monkeypatch.setattr(tracking, "answer_nll", unexpected)
    write_json(tmp_path / "training-summary.json", {"cumulative_examples": 6})
    for _ in range(2):  # idempotent on retry
        tracking.record_evaluation(
            model,
            tokenizer,
            rows,
            config,
            schedule,
            3,
            tmp_path,
            Budget(1000),
            "cpu",
            existing={"predictions": predictions, "metrics": {"answer_nll": 0.5, "seconds": 2}},
            existing_nll_seconds=1,
        )
    result = json.loads((tmp_path / "tracking/step-3/accuracy.json").read_text())
    assert result["accuracy"] == 50
    assert result["evaluation_seconds"] == 3
    assert result["example_ids"] == [0, 1]
