import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch
import yaml
from test_training import tiny_model

from dora_spectral.adapters.model import attach
from dora_spectral.engine import tracking
from dora_spectral.engine.training import Budget, BudgetExpired, train
from dora_spectral.reporting.results import read_json
from dora_spectral.workflows import gsm8k_evaluation, records
from dora_spectral.workflows.runs import Measurements, RunSpec, load_checkpoint, train_run
from experiments import rank_sensitivity as experiment


def test_plan_preserves_fixed_recipe():
    from pathlib import Path

    recipe = yaml.safe_load(Path("configs/rank_sensitivity.yaml").read_text())
    assert experiment.TRAINING_DATA == experiment.EVALUATION_DATA
    assert experiment.TRAINING_DATA.sample_size is None
    assert experiment.EVALUATION_DATA.dataset == recipe["dataset"]
    assert experiment.EVALUATION_DATA.revision == recipe["dataset_revision"]
    config = experiment.training_config(experiment.run_plan([16])[0])
    for key, value in config.items():
        if key in recipe:
            assert value == recipe[key]
    jobs = experiment.run_plan([4, 16])
    assert len(jobs) == 24
    assert [(j.seed, j.condition) for j in jobs if j.rank == 4] == [
        (seed, condition) for seed in (101, 202, 303) for condition in ("A-S", "A-R", "D-S", "D-R")
    ]


def test_single_run_dry_run_creates_no_output(tmp_path, capsys):
    output = tmp_path / "outputs"
    assert (
        experiment.main(
            [
                "train",
                "--ranks",
                "4",
                "--conditions",
                "D-R",
                "--seeds",
                "101",
                "--directory",
                str(output),
                "--dry-run",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == [asdict(RunSpec(4, 101, "D-R", 1e-4, 1))]
    assert not output.exists()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    settings = replace(experiment.SETTINGS, batch_size=2, microbatch_size=1, diagnostics=False)
    spec = RunSpec(2, 101, "D-R", 1e-4, 1)
    config = settings.config(spec)
    config["pad_id"] = 0
    measurements = Measurements(loss_steps=(0, 1, 2, "final"))
    rows = [{"id": i, "input_ids": [1, 2, 3], "labels": [-100, 2, 3]} for i in range(500)]
    counts = []
    monkeypatch.setattr(records, "export_run", lambda *a: tmp_path)
    monkeypatch.setattr(records, "environment", lambda: {})
    monkeypatch.setattr(tracking, "answer_nll", lambda *a: 0.5)
    monkeypatch.setattr(gsm8k_evaluation, "answer_nll", lambda *a: 0.5)

    def evaluate(model, tokenizer, rows, config, directory, budget, device):
        from dora_spectral.common.io import write_json

        counts.append(len(rows))
        write_json(directory / "predictions.json", [{"id": r["id"], "correct": True} for r in rows])
        return {"count": len(rows), "accuracy": 100, "seconds": 1}

    monkeypatch.setattr(gsm8k_evaluation, "evaluate_gsm8k", evaluate)

    def run(root):
        model = tiny_model()
        attach(model, spec.condition, spec.rank, spec.gamma, spec.seed)
        budget = Budget(1000)
        steps, evaluator = gsm8k_evaluation.development_evaluator(
            model,
            SimpleNamespace(padding_side="right"),
            rows[:2],
            rows,
            config=config,
            measurements=measurements,
            directory=root,
            budget=budget,
            device="cpu",
        )
        return train_run(
            model,
            rows[:2],
            spec=spec,
            settings=settings,
            pad_id=0,
            directory=root,
            budget=budget,
            metadata={"identity": "test"},
            evaluate=evaluator,
            evaluation_steps=steps,
            reports=tmp_path / "reports",
            device="cpu",
        )

    return spec, config, rows, counts, run


def test_training_matches_plain_loop_and_returns_result(setup, tmp_path):
    spec, config, rows, counts, run = setup
    reference = tiny_model()
    attach(reference, spec.condition, spec.rank, spec.gamma, spec.seed)
    train(reference, rows[:2], config, spec.seed, 3, tmp_path / "plain", Budget(1000), {}, "cpu")
    result = run(tmp_path / "tracked")
    assert result.completed and result.completed_steps == 3
    assert result.metrics["completed_steps"] == 3
    assert counts == [128, 128, 500]
    a = torch.load(tmp_path / "plain/checkpoint.pt", weights_only=False)
    b = torch.load(result.checkpoint, weights_only=False)
    torch.testing.assert_close(a["adapters"], b["adapters"], atol=0, rtol=0)
    torch.testing.assert_close(a["optimizer"], b["optimizer"], atol=0, rtol=0)
    for step in range(4):
        assert (result.directory / f"tracking/step-{step}/loss.json").exists()


def test_resume_retries_epoch_evaluation(setup, tmp_path, monkeypatch):
    _, _, _, counts, run = setup
    original = gsm8k_evaluation.evaluate_gsm8k
    calls = 0

    def interrupted(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise BudgetExpired()
        return original(*args)

    monkeypatch.setattr(gsm8k_evaluation, "evaluate_gsm8k", interrupted)
    result = run(tmp_path / "resume")
    assert not result.completed and result.completed_steps == 2
    result = run(tmp_path / "resume")
    assert result.completed and result.completed_steps == 3
    assert counts == [128, 128, 500]
    assert len((result.directory / "training.jsonl").read_text().splitlines()) == 3


def test_checkpoint_requires_explicit_matching_identity(setup, tmp_path):
    *_, run = setup
    result = run(tmp_path / "trained")
    state = load_checkpoint(
        result.checkpoint, expected_metadata={"identity": "test"}, expected_steps=3
    )
    assert state
    with pytest.raises(ValueError, match="checkpoint"):
        load_checkpoint(
            result.checkpoint, expected_metadata={"identity": "other"}, expected_steps=3
        )
    with pytest.raises(ValueError, match="checkpoint"):
        load_checkpoint(result.checkpoint, expected_metadata={"identity": "test"}, expected_steps=2)


def test_reporting_changes_do_not_change_execution_identity(monkeypatch):
    from dora_spectral.common import provenance

    monkeypatch.setattr(
        provenance,
        "source_hashes",
        lambda: {
            "engine/training.py": "train",
            "reporting/fixed_setting_report.py": "plot",
            "tasks/gsm8k.py": "data",
        },
    )
    assert provenance.execution_hashes() == {
        "engine/training.py": "train",
        "tasks/gsm8k.py": "data",
    }


def test_fixed_initialization_does_not_create_selection_file(tmp_path, monkeypatch):
    from dora_spectral.workflows import execution

    config = experiment.training_config(experiment.run_plan([4])[0])
    monkeypatch.setattr(execution, "run_metadata", lambda c, *a, **kw: {"config": c})
    kwargs = dict(
        seeds=experiment.SEEDS,
        epoch_counts=experiment.MEASUREMENTS.epoch_counts,
        script=experiment.__file__,
    )
    examples = {"train": [{"id": 0}], "development": [{"id": 1}]}
    execution.initialize(tmp_path, config, {}, examples, **kwargs)
    assert not (tmp_path / "selection.json").exists()
    original = read_json(tmp_path / "settings.json")
    execution.initialize(tmp_path, config, {}, examples, **kwargs)
    assert original == read_json(tmp_path / "settings.json")
    with pytest.raises(ValueError, match="settings or code changed"):
        execution.initialize(tmp_path, dict(config, max_length=2048), {}, examples, **kwargs)


def test_experiment_composes_model_training_and_explicit_checkpoint(setup, tmp_path, monkeypatch):
    from functools import partial

    from dora_spectral.adapters.model import adapter_state
    from dora_spectral.common.io import write_json

    spec, _, rows, _, _ = setup
    monkeypatch.setattr(
        experiment,
        "SETTINGS",
        replace(experiment.SETTINGS, batch_size=2, microbatch_size=1, diagnostics=False),
    )
    monkeypatch.setattr(experiment, "MEASUREMENTS", Measurements(loss_steps=(0, 1, 2, "final")))
    monkeypatch.setattr(
        experiment,
        "load_components",
        lambda c: (tiny_model(), SimpleNamespace(pad_token_id=0, padding_side="right")),
    )
    monkeypatch.setattr(
        experiment,
        "development_evaluator",
        partial(gsm8k_evaluation.development_evaluator, device="cpu"),
    )
    monkeypatch.setattr(experiment, "train_run", partial(train_run, device="cpu"))
    settings = {
        "horizon": 3,
        "experiment_sha256": "script",
        "config": experiment.training_config(spec, rows[:2]),
    }
    prepared = {"examples_sha256": "data"}
    result = experiment.train_one(
        spec,
        {"train": rows[:2], "development": rows},
        prepared,
        settings,
        tmp_path,
        tmp_path / "training",
        Budget(1000),
        tmp_path / "reports",
    )
    assert result.completed
    saved = torch.load(result.checkpoint, weights_only=False)
    test_rows = [dict(rows[0], id=i) for i in range(1319)]
    monkeypatch.setattr(experiment, "prepare_test", lambda *a: (test_rows, {"count": 1319}))

    def score(model, tokenizer, rows, config, directory, budget):
        torch.testing.assert_close(adapter_state(model), saved["adapters"], atol=0, rtol=0)
        return {"count": len(rows), "accuracy": 100}

    monkeypatch.setattr(experiment, "score", score)
    identity = tmp_path / "explicit-settings.json"
    write_json(identity, settings)
    outcome = experiment.test_one(
        spec,
        prepared,
        settings,
        tmp_path,
        tmp_path / "arbitrary/test-output",
        Budget(1000),
        tmp_path / "reports",
        checkpoint=result.checkpoint,
        settings_path=identity,
    )
    assert outcome.completed and outcome.metrics["count"] == 1319
    assert not (tmp_path / "selection.json").exists()


def test_single_run_skips_completion_and_keeps_paired_test_gate(tmp_path, monkeypatch):
    from dora_spectral.common.io import write_json
    from dora_spectral.workflows.runs import RunResult

    monkeypatch.setattr(experiment, "load_prepared", lambda *a: ({}, {"train": [{}]}))
    monkeypatch.setattr(experiment, "initialize", lambda *a, **k: {})
    monkeypatch.setattr(experiment, "require_validation", lambda *a: None)
    monkeypatch.setattr(experiment, "require_gpu", lambda: None)
    calls = []

    def one(spec, examples, prepared, settings, data, root, budget, reports):
        calls.append(spec)
        write_json(root / "status.json", {"status": "complete"})
        return RunResult(True, root, 3, {}, root / "checkpoint.pt")

    monkeypatch.setattr(experiment, "train_one", one)
    args = SimpleNamespace(
        command="train",
        ranks=[4],
        conditions=["D-R"],
        seeds=[101],
        directory=tmp_path,
        reports=tmp_path / "reports",
    )
    experiment.execute(args, lambda: Budget(1000))
    experiment.execute(args, lambda: Budget(1000))
    assert calls == [RunSpec(4, 101, "D-R", 1e-4, 1)]
    args.command = "test"
    with pytest.raises(ValueError, match="all paired training"):
        experiment.execute(args, lambda: Budget(1000))
