import copy
from fractions import Fraction

import pytest
import torch
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from support import saved_run, tiny_model, tiny_tokenizer

from dora_spectral.adapters.model import CONDITIONS, attach
from dora_spectral.data.batching import collate
from dora_spectral.data.gsm8k import (
    encode_example,
    split_examples,
)
from dora_spectral.data.gsm8k_answers import parse_answer, score_answer
from dora_spectral.evaluation import target_loss
from dora_spectral.training import Budget, train


class Tokenizer:
    eos_token_id = 999

    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]


def test_masking_calculator_and_padding():
    row = encode_example(Tokenizer(), {"question": "2 + 2?", "answer": "<<2+2=4>>4\n#### 4"})
    boundary = row["labels"].index(ord(" "))
    assert all(token == -100 for token in row["labels"][:boundary])
    assert row["labels"][-1] == 999
    assert ord("<") not in row["labels"]
    shorter = {"input_ids": [1, 2], "labels": [-100, 2]}
    batch = collate([row, shorter], tiny_tokenizer(pad_id=999, eos_id=999))
    assert batch["attention_mask"][0, len(row["input_ids"]) - 1] == 1
    assert batch["labels"][0, len(row["labels"]) - 1] == 999
    assert batch["attention_mask"][1].sum() == 2
    assert (batch["labels"][1, 2:] == -100).all()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("work\n#### 1,250.00", Fraction(1250)),
        ("#### -0.5", Fraction(-1, 2)),
        ("#### 1/2", Fraction(1, 2)),
        ("#### 1\nmore text", None),
        ("no delimiter 42", None),
        ("#### 1,25", None),
        ("#### 1/0", None),
        ("#### 2\n#### 3", Fraction(3)),
    ],
)
def test_parser(text, expected):
    assert parse_answer(text) == expected
    assert not score_answer(text, "#### 3", truncated=True)


def test_split_repeatability_duplicate_groups_and_sizes():
    examples = [{"question": f"question {i}", "answer": "#### 1"} for i in range(1100)]
    examples.append({"question": " QUESTION   3 ", "answer": "#### 1"})
    split = split_examples(examples)
    assert split == split_examples(examples)
    assert sum(map(len, split.values())) == 1101
    locations = [
        name for name, rows in split.items() if any(row["id"] in (3, 1100) for row in rows)
    ]
    assert len(locations) == 1
    assert len(split["pilot"]) >= 500 and len(split["development"]) >= 500


def test_shifted_token_loss_and_accumulation():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 7, requires_grad=True)
    labels = torch.tensor([[-100, -100, 2, 3], [-100, 1, 2, -100]])
    total = (labels[:, 1:] != -100).sum()
    loss = target_loss(logits, labels) / total
    expected = torch.nn.functional.cross_entropy(
        torch.stack([logits[0, 1], logits[0, 2], logits[1, 0], logits[1, 1]]),
        torch.tensor([2, 3, 1, 2]),
    )
    torch.testing.assert_close(loss, expected)
    full_gradient = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    accumulated = sum(target_loss(logits[i : i + 1], labels[i : i + 1]) / total for i in range(2))
    torch.testing.assert_close(torch.autograd.grad(accumulated, logits)[0], full_gradient)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_tiny_transformer_initialization_learning_reload(condition, tmp_path):
    model = tiny_model().eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    initial = model(ids).logits.detach()
    model, audit = attach(model, condition, rank=2, gamma=1, seed=7, cache_dir=tmp_path)
    torch.testing.assert_close(model(ids).logits, initial, atol=1e-6, rtol=1e-5)
    assert len(audit["layers"]) == 2
    frozen = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    }
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    model(ids, labels=ids).loss.backward()
    optimizer.step()
    assert not torch.equal(model(ids).logits, initial)
    for name, parameter in model.named_parameters():
        if name in frozen:
            assert torch.equal(parameter, frozen[name])
    trained = model(ids).logits.detach()
    restored = tiny_model().eval()
    restored, _ = attach(restored, condition, rank=2, gamma=1, seed=7, cache_dir=tmp_path)
    set_peft_model_state_dict(restored, get_peft_model_state_dict(model))
    torch.testing.assert_close(restored(ids).logits, trained, atol=0, rtol=0)


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_resume_matches_uninterrupted_training(tmp_path, condition, dtype):
    model = tiny_model(tied=True).to(dtype)
    model, _ = attach(model, condition, rank=2, gamma=1, seed=2)
    split_model = copy.deepcopy(model)
    rows = [
        {"input_ids": list(range(1, n + 1)), "labels": [-100] + list(range(2, n + 1))}
        for n in (2, 3, 4, 5, 6)
    ]
    config = {
        "learning_rate": 0.01,
        "batch_size": 3,
        "microbatch_size": 1,
        "epochs": 3,
        "warmup_fraction": 0.03,
        "pad_id": 0,
    }
    metadata = {"condition": condition, "seed": 0}
    train(
        model,
        rows,
        config,
        0,
        6,
        tmp_path / "full",
        Budget(1000),
        metadata,
        device="cpu",
        tokenizer=tiny_tokenizer(),
    )
    train(
        split_model,
        rows,
        config,
        0,
        2,
        tmp_path / "split",
        Budget(1000),
        metadata,
        device="cpu",
        tokenizer=tiny_tokenizer(),
    )
    train(
        split_model,
        rows,
        config,
        0,
        6,
        tmp_path / "split",
        Budget(1000),
        metadata,
        device="cpu",
        tokenizer=tiny_tokenizer(),
    )
    for key in ("model", "optimizer"):
        torch.testing.assert_close(
            saved_run(tmp_path / "full")[key], saved_run(tmp_path / "split")[key], atol=0, rtol=0
        )
    assert saved_run(tmp_path / "split")["step"] == 6
    import json

    state = json.loads((tmp_path / "split/trainer_state.json").read_text())
    assert state["num_input_tokens_seen"] == 60


@pytest.mark.parametrize("condition", CONDITIONS)
def test_stock_loss_accumulation_matches_full_batches(tmp_path, condition):
    model = tiny_model()
    model, _ = attach(model, condition, 2, 1, 101)
    accumulated = copy.deepcopy(model)
    rows = [
        {"input_ids": list(range(1, n + 1)), "labels": [-100] + list(range(2, n + 1))}
        for n in (2, 3, 4, 5, 6)
    ]
    config = {
        "learning_rate": 0.01,
        "batch_size": 3,
        "microbatch_size": 3,
        "epochs": 3,
        "warmup_fraction": 0.03,
        "pad_id": 0,
    }
    train(
        model,
        rows,
        config,
        101,
        6,
        tmp_path / "batch",
        Budget(1000),
        {},
        "cpu",
        tokenizer=tiny_tokenizer(),
    )
    train(
        accumulated,
        rows,
        dict(config, microbatch_size=1),
        101,
        6,
        tmp_path / "accumulated",
        Budget(1000),
        {},
        "cpu",
        tokenizer=tiny_tokenizer(),
    )
    torch.testing.assert_close(model.state_dict(), accumulated.state_dict(), atol=2e-6, rtol=2e-5)


def test_uses_stock_trainer_and_rejects_nonfinite_training(tmp_path, monkeypatch):
    from transformers import Trainer

    import dora_spectral.training as training

    captured = []

    def create(**kwargs):
        assert "compute_loss_func" not in kwargs
        captured.append(kwargs)
        return Trainer(**kwargs)

    monkeypatch.setattr(training, "Trainer", create)
    model = tiny_model()
    model, _ = attach(model, "D-R", 2, 1, 101)
    with torch.no_grad():
        model.lm_head.weight[0, 0] = float("nan")
    config = {
        "learning_rate": 0.01,
        "batch_size": 1,
        "microbatch_size": 1,
        "epochs": 1,
        "warmup_fraction": 0.03,
        "pad_id": 0,
    }
    with pytest.raises(training.NumericalFailure):
        train(
            model,
            [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}],
            config,
            101,
            1,
            tmp_path,
            Budget(1000),
            {},
            "cpu",
            tokenizer=tiny_tokenizer(),
        )
    assert captured[0]["args"].lr_scheduler_type == "cosine"


def test_budget_reserve_and_prior_spend():
    from dora_spectral.training import BudgetExpired

    budget = Budget(100, previous=90)
    with pytest.raises(BudgetExpired):
        budget.check(reserve=11)
    budget.check(reserve=1)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_bf16_initialization_and_generation_reload(condition):
    model = tiny_model().to(torch.bfloat16).eval()
    ids = torch.tensor([[1, 2, 3]])
    initial = model(ids).logits.detach()
    model, _ = attach(model, condition, rank=2, gamma=1, seed=3)
    torch.testing.assert_close(model(ids).logits, initial, atol=0, rtol=0)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    model(ids, labels=ids).loss.backward()
    optimizer.step()
    logits = model(ids).logits.detach()
    generated = model.generate(ids, max_new_tokens=3, do_sample=False, pad_token_id=0)
    restored = tiny_model().to(torch.bfloat16).eval()
    restored, _ = attach(restored, condition, rank=2, gamma=1, seed=3)
    set_peft_model_state_dict(restored, get_peft_model_state_dict(model))
    torch.testing.assert_close(restored(ids).logits, logits, atol=0, rtol=0)
    assert torch.equal(
        restored.generate(ids, max_new_tokens=3, do_sample=False, pad_token_id=0), generated
    )


def test_budget_stop_saves_completed_update_and_resumes(tmp_path):
    from dora_spectral.training import BudgetExpired, latest_checkpoint

    model = tiny_model()
    model, _ = attach(model, "D-R", 2, 1, 101)
    reference = copy.deepcopy(model)
    rows = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}]
    config = {
        "learning_rate": 0.01,
        "batch_size": 1,
        "microbatch_size": 1,
        "epochs": 3,
        "warmup_fraction": 0.03,
        "pad_id": 0,
    }
    budget = Budget(1000)

    def measure(step, progress):
        if step == 1:
            budget.cancelled = True

    with pytest.raises(BudgetExpired):
        train(
            model,
            rows,
            config,
            101,
            3,
            tmp_path / "interrupted",
            budget,
            {},
            "cpu",
            evaluation_steps=[0, 1],
            evaluate=measure,
            tokenizer=tiny_tokenizer(),
        )
    assert latest_checkpoint(tmp_path / "interrupted").name == "checkpoint-1"
    train(
        model,
        rows,
        config,
        101,
        3,
        tmp_path / "interrupted",
        Budget(1000),
        {},
        "cpu",
        tokenizer=tiny_tokenizer(),
    )
    train(
        reference,
        rows,
        config,
        101,
        3,
        tmp_path / "full",
        Budget(1000),
        {},
        "cpu",
        tokenizer=tiny_tokenizer(),
    )
    torch.testing.assert_close(
        saved_run(tmp_path / "interrupted")["model"],
        saved_run(tmp_path / "full")["model"],
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compact_checkpoint_restores_frozen_factors_and_tied_model(tmp_path, condition, dtype):
    from peft import PeftModel

    from dora_spectral.training import latest_checkpoint, load_checkpoint

    model, _ = attach(tiny_model(tied=True).to(dtype), condition, 2, 1, 101)
    assert isinstance(model, PeftModel)
    rows = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}]
    config = {
        "learning_rate": 0.01,
        "batch_size": 1,
        "microbatch_size": 1,
        "epochs": 3,
        "warmup_fraction": 0.03,
    }
    train(
        model, rows, config, 101, 2, tmp_path, Budget(1000), {}, "cpu", tokenizer=tiny_tokenizer()
    )
    checkpoint = latest_checkpoint(tmp_path)
    assert (checkpoint / "adapter_model.safetensors").exists()
    assert not (checkpoint / "model.safetensors").exists()
    saved = saved_run(tmp_path)["model"]
    assert all("lora_" in name for name in saved)
    if condition not in {"L0", "D0"}:
        assert any("lora_initial_A" in name for name in saved)
        assert any("lora_initial_B" in name for name in saved)
    restored, _ = attach(tiny_model(tied=True).to(dtype), condition, 2, 1, 101)
    for name, value in restored.named_buffers():
        if "lora_initial_" in name:
            value.zero_()
    load_checkpoint(checkpoint, restored, expected_metadata={}, expected_steps=2)
    torch.testing.assert_close(model.state_dict(), restored.state_dict(), atol=0, rtol=0)
    assert all(p.dtype == torch.float32 for p in restored.parameters() if p.requires_grad)
    assert all(
        not value.requires_grad
        for name, value in restored.named_buffers()
        if "lora_initial_" in name
    )


def test_missing_checkpoint_is_rejected_before_loading(tmp_path):
    from dora_spectral.training import load_checkpoint

    model, _ = attach(tiny_model(), "D-R", 2, 1, 101)
    for path in (None, tmp_path / "missing"):
        with pytest.raises(ValueError, match="checkpoint is required"):
            load_checkpoint(path, model, expected_metadata={}, expected_steps=3)


def snapshot_config():
    return {
        "learning_rate": 0.01,
        "batch_size": 1,
        "microbatch_size": 1,
        "epochs": 3,
        "warmup_fraction": 0.03,
        "pad_id": 0,
    }


def test_snapshots_keep_adapter_weights_that_trainer_rotates_away(tmp_path):
    from safetensors.torch import load_file

    from dora_spectral.training import latest_checkpoint

    model, _ = attach(tiny_model(), "D-S", 2, 1, 101)
    rows = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}]
    directory = tmp_path / "run"
    train(
        model,
        rows,
        snapshot_config(),
        101,
        3,
        directory,
        Budget(1000),
        {},
        "cpu",
        tokenizer=tiny_tokenizer(),
        snapshot_steps=[1, 2, 3],
    )
    # save_total_limit keeps one checkpoint; snapshots keep the trajectory.
    assert [path.name for path in directory.glob("checkpoint-*")] == ["checkpoint-3"]
    snapshots = directory / "snapshots"
    assert sorted(path.name for path in snapshots.iterdir()) == ["step-1", "step-2", "step-3"]
    weights = {
        step: load_file(snapshots / f"step-{step}" / "adapter_model.safetensors") for step in (1, 3)
    }
    for saved in weights.values():
        assert any("lora_initial_A" in name for name in saved)
        assert any("lora_magnitude_vector" in name for name in saved)
        assert (snapshots / "step-1" / "adapter_config.json").exists()
    trained = [name for name in weights[1] if "lora_B" in name]
    assert any(not torch.equal(weights[1][name], weights[3][name]) for name in trained)
    final = load_file(latest_checkpoint(directory) / "adapter_model.safetensors")
    torch.testing.assert_close(weights[3], final, atol=0, rtol=0)
    assert not list(directory.glob("snapshots/*.tmp"))


def test_snapshots_are_off_by_default(tmp_path):
    model, _ = attach(tiny_model(), "A-R", 2, 1, 101)
    rows = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}]
    train(
        model,
        rows,
        snapshot_config(),
        101,
        3,
        tmp_path / "run",
        Budget(1000),
        {},
        "cpu",
        tokenizer=tiny_tokenizer(),
    )
    assert not (tmp_path / "run" / "snapshots").exists()


def test_snapshot_lost_to_interruption_is_recovered_on_resume(tmp_path):
    from dora_spectral.training import BudgetExpired

    model, _ = attach(tiny_model(), "E-R", 2, 1, 101)
    rows = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}]
    directory = tmp_path / "run"
    budget = Budget(1000)

    def measure(step, progress):
        if step == 1:
            budget.cancelled = True

    arguments = (model, rows, snapshot_config(), 101, 3, directory)
    options = dict(tokenizer=tiny_tokenizer(), snapshot_steps=[1, 3], evaluation_steps=[0, 1])
    with pytest.raises(BudgetExpired):
        train(*arguments, budget, {}, "cpu", evaluate=measure, **options)
    saved = (directory / "checkpoint-1" / "adapter_model.safetensors").read_bytes()
    # Simulate a process killed after Trainer saved checkpoint-1 but before the copy.
    import shutil

    shutil.rmtree(directory / "snapshots" / "step-1")
    train(*arguments, Budget(1000), {}, "cpu", **options)
    assert (directory / "snapshots/step-1/adapter_model.safetensors").read_bytes() == saved
    assert (directory / "snapshots/step-3").exists()
