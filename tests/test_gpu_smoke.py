"""Opt-in real-model pilot. RUN_GPU_SMOKE=1 uses one native-BF16 CUDA GPU."""

import os
import time

import pytest
import torch
from safetensors.torch import load_file

from dora_spectral.adapters.model import attach
from dora_spectral.common.io import read_json, write_json
from dora_spectral.evaluation import answer_nll, generate_responses
from dora_spectral.models import load_components, require_gpu
from dora_spectral.runs import RunSpec
from dora_spectral.training import Budget, latest_checkpoint, load_checkpoint, train
from experiments.metamathqa import SETTINGS


@pytest.mark.skipif(os.environ.get("RUN_GPU_SMOKE") != "1", reason="opt-in actual-model GPU pilot")
def test_actual_model_longest_batch_compact_resume(tmp_path):
    require_gpu()
    # Keep evidence when GPU_PILOT_DIR is set; pytest's temporary output is otherwise ephemeral.
    from pathlib import Path

    directory = Path(os.environ.get("GPU_PILOT_DIR", str(tmp_path)))
    directory.mkdir(parents=True, exist_ok=True)
    spec = RunSpec(16, 101, "E-S", 2e-4, 1)
    config = SETTINGS.config(spec)
    model, tokenizer = load_components(config)
    model, _ = attach(model, spec.condition, spec.rank, spec.gamma, spec.seed)
    base = next(
        module.base_layer.weight for module in model.modules() if hasattr(module, "base_layer")
    )
    frozen = base.detach().clone()
    # Full-length batch exercises the current model's memory limit without downloading a dataset.
    tokens = tokenizer.encode(
        "Question: What is two plus two? Answer: four.", add_special_tokens=False
    )
    ids = (tokens * (config["max_length"] // len(tokens) + 1))[: config["max_length"] - 1] + [
        tokenizer.eos_token_id
    ]
    rows = [dict(input_ids=ids, labels=[-100] * 16 + ids[16:]) for _ in range(config["batch_size"])]
    metadata = {"pilot": True, "condition": spec.condition, "config": config}
    budget = Budget(3600)
    started = time.monotonic()
    train(model, rows, config, spec.seed, 2, directory, budget, metadata, tokenizer=tokenizer)
    first_save_seconds = time.monotonic() - started
    checkpoint = latest_checkpoint(directory)
    weights = load_file(checkpoint / "adapter_model.safetensors")
    assert all("base_layer" not in name for name in weights)
    assert not list(checkpoint.glob("model*.safetensors"))
    assert any("lora_initial_A" in name for name in weights)
    started = time.monotonic()
    load_checkpoint(checkpoint, model, expected_metadata=metadata, expected_steps=2)
    load_seconds = time.monotonic() - started
    result = train(
        model, rows, config, spec.seed, 3, directory, budget, metadata, tokenizer=tokenizer
    )
    assert result["completed_steps"] == 3
    torch.testing.assert_close(base, frozen, atol=0, rtol=0)
    nll = answer_nll(model, rows, config, budget, tokenizer=tokenizer)
    assert torch.isfinite(torch.tensor(nll))
    history = read_json(directory / "trainer_state.json")["log_history"]
    assert all(torch.isfinite(torch.tensor(row["loss"])) for row in history if "loss" in row)
    started = time.monotonic()
    generate_responses(
        model,
        tokenizer,
        ["Question: What is two plus two?\nAnswer:"],
        max_new_tokens=config["max_new_tokens"],
        budget=budget,
    )
    write_json(
        directory / "gpu-pilot.json",
        {
            "device": torch.cuda.get_device_name(),
            "longest_batch_tokens": len(ids),
            "first_two_updates_and_saves_seconds": first_save_seconds,
            "adapter_load_seconds": load_seconds,
            "generation_one_prompt_seconds": time.monotonic() - started,
            "checkpoint_bytes": sum(
                p.stat().st_size for p in latest_checkpoint(directory).rglob("*") if p.is_file()
            ),
            "summary": result,
            "limit": (
                "Synthetic long batch; measure actual 128/500-example generation "
                "before budgeting the study."
            ),
        },
    )
