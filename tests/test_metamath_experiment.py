import json
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from test_training import tiny_model

from dora_spectral.adapters.model import attach
from dora_spectral.common.io import read_json, write_json
from dora_spectral.engine.training import Budget, BudgetExpired, train
from dora_spectral.reporting.tuned_math import convergence_rows
from dora_spectral.workflows import math_metrics, records, tuning
from dora_spectral.workflows.runs import RunSpec
from experiments import metamathqa as experiment


def test_default_plan_and_condition_seed_filter(tmp_path, capsys):
    assert experiment.main(["tune", "--directory", str(tmp_path / "untouched"), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["rank"] == 16 and plan["gamma"] == 1
    assert plan["learning_rates"] == [1e-5, 2e-5, 2e-4, 5e-4, 2e-3]
    assert (plan["screening_runs"], plan["promotions"], plan["confirmation_runs"]) == (40, 16, 48)
    assert plan["tuning_seed"] not in plan["confirmation_seeds"]
    assert not (tmp_path / "untouched").exists()
    experiment.main(["confirm", "--conditions", "E-S", "--seeds", "101", "--dry-run"])
    assert json.loads(capsys.readouterr().out)["confirmation_runs"] == 1


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setattr(
        experiment,
        "SETTINGS",
        replace(experiment.SETTINGS, batch_size=2, microbatch_size=1, diagnostics=False),
    )
    monkeypatch.setattr(experiment, "RANK", 2)
    monkeypatch.setattr(experiment, "CONDITIONS", ("A-S", "A-R"))
    monkeypatch.setattr(experiment, "SEEDS", (101, 202, 303))
    monkeypatch.setattr(experiment, "LEARNING_RATES", (1e-5, 2e-4, 2e-3))
    monkeypatch.setattr(experiment, "META_INTERVAL", 2)
    monkeypatch.setattr(experiment, "META_SUBSET_SIZE", 1)
    rows = [
        {
            "id": i,
            "question": f"q{i}",
            "answer": "#### 4",
            "input_ids": [1, 2, 3],
            "labels": [-100, 2, 3],
        }
        for i in range(4)
    ]
    examples = {
        "train": rows[:2],
        "training_development": [dict(row, id=row["id"] + 10) for row in rows[:2]],
        "development": rows,
        "pilot": rows,
    }
    prepared = {
        "examples_sha256": "data",
        "datasets": {"training": {"dataset": "meta"}, "evaluation": {"dataset": "gsm"}},
    }
    monkeypatch.setattr(experiment, "prepare", lambda *a: prepared)
    monkeypatch.setattr(experiment, "load_prepared", lambda *a: (prepared, examples))
    monkeypatch.setattr(
        experiment,
        "load_components",
        lambda *a: (tiny_model(), SimpleNamespace(pad_token_id=0, padding_side="right")),
    )
    monkeypatch.setattr(experiment, "require_gpu", lambda: None)
    monkeypatch.setattr(experiment, "train_one", partial(experiment.train_one, device="cpu"))
    monkeypatch.setattr(experiment, "test_one", partial(experiment.test_one, device="cpu"))
    monkeypatch.setattr(records, "environment", lambda: {})
    monkeypatch.setattr(records, "export_run", lambda directory: directory)
    monkeypatch.setattr(math_metrics, "answer_nll", lambda *a: 1.0)

    def score(model, tokenizer, rows, config, root, budget, device):
        if "measurements" in root.parts:
            checkpoint = torch.load(root.parents[2] / "checkpoint.pt", weights_only=False)
            early = checkpoint["step"] <= 1
            count = {1e-5: (4 if early else 1), 2e-4: (3 if early else 4), 2e-3: 0}[
                config["learning_rate"]
            ]
        else:
            count = len(rows)
        predictions = [
            {
                "id": row["id"],
                "question_sha256": f"q{row['id']}",
                "reference_answer": "4",
                "text": "#### 4" if i < count else "#### 0",
                "truncated": False,
                "parsed": "4" if i < count else "0",
                "correct": i < count,
            }
            for i, row in enumerate(rows)
        ]
        write_json(root / "predictions.json", predictions)
        return {
            "accuracy": 100 * count / len(rows),
            "answer_nll": 1.0,
            "count": len(rows),
            "seconds": 1,
            "decoding": {"do_sample": False, "max_new_tokens": 512},
        }

    monkeypatch.setattr(math_metrics, "score", score)
    monkeypatch.setattr(experiment, "score", score)
    monkeypatch.setattr(
        experiment,
        "prepare_test",
        lambda *a: ([dict(rows[0], id=i) for i in range(1319)], {"count": 1319}),
    )

    def validate(directory, data, config, *args, **kwargs):
        plan = read_json(directory / "settings.json")
        write_json(
            directory / "validation.json",
            {
                "passed": True,
                "config": config,
                "source_sha256": plan["source_sha256"],
                "data_sha256": plan["data_sha256"],
            },
        )

    monkeypatch.setattr(experiment, "validate_rank", validate)
    args = SimpleNamespace(
        command="run",
        directory=tmp_path,
        conditions=["A-S", "A-R"],
        seeds=[101, 202, 303],
        resamples=100,
        validation_overfit_steps=100,
    )
    return args, prepared, examples


def test_tuned_workflow_resume_test_and_offline_analysis(toy, monkeypatch):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    args, prepared, examples = toy
    experiment.execute(args, lambda: Budget(1000))
    root = args.directory
    plan = read_json(root / "settings.json")
    assert plan["horizon"] == 3 and plan["epoch_steps"] == 1
    assert plan["accuracy_scope"] == "confirmation"
    assert not list((root / "tuning").glob("**/gsm8k-development-subset"))
    for condition in plan["conditions"]:
        selected = read_json(root / "tuning" / condition / "selection.json")
        assert selected["learning_rate"] == 2e-4
        assert read_json(root / "tuning" / condition / "promotions.json")["learning_rates"] == [
            1e-5,
            2e-4,
        ]
        assert len(selected["finalists"]) == 2
    selected_root = root / "tuning/A-R/lr-0.0002"
    checkpoint = torch.load(selected_root / "checkpoint.pt", weights_only=False)
    reference = tiny_model()
    attach(reference, "A-R", 2, 1, 10)
    config = dict(experiment.config_for(RunSpec(2, 10, "A-R", 2e-4, 1)), pad_id=0)
    train(reference, examples["train"], config, 10, 3, root / "reference", Budget(1000), {}, "cpu")
    expected = torch.load(root / "reference/checkpoint.pt", weights_only=False)
    torch.testing.assert_close(checkpoint["adapters"], expected["adapters"], atol=0, rtol=0)
    torch.testing.assert_close(checkpoint["optimizer"], expected["optimizer"], atol=0, rtol=0)
    summary = read_json(root / "analysis/statistics.json")
    assert summary["selected_learning_rates"] == {"A-S": 2e-4, "A-R": 2e-4}
    assert summary["contrasts"]["delta_A"]["mean_pp"] == 0
    assert len(list((root / "analysis/figures").rglob("*.png"))) == 12
    metrics = list((root / "confirmation/A-S-s101/measurements").glob("*/step-*/metrics.json"))
    assert len(metrics) == 13
    meta = [read_json(path) for path in metrics if path.parents[1].name == "metamathqa-development"]
    assert all(row["count"] == 1 for row in meta)
    assert len({tuple(row["example_ids"]) for row in meta}) == 1
    full = read_json(
        math_metrics.metric_path(root / "confirmation/A-S-s101", "metamathqa-development-full", 3)
    )
    assert full["count"] == 2
    original = (root / "confirmation/A-S-s101/training.jsonl").read_bytes()
    args.command = "confirm"
    monkeypatch.setattr(
        experiment, "train_one", lambda *a, **k: pytest.fail("completed run repeated")
    )
    experiment.execute(args, lambda: Budget(1000))
    assert original == (root / "confirmation/A-S-s101/training.jsonl").read_bytes()
    args.command = "analyze"
    monkeypatch.setattr(
        experiment, "load_prepared", lambda *a: pytest.fail("analysis needs no training cache")
    )
    experiment.execute(args, lambda: Budget(1000))

    from dora_spectral.reporting.archive import create, restore

    archive = root.parent / f"{root.name}-analysis.tar.gz"
    restored = root.parent / f"{root.name}-restored"
    create(root, archive, mode="analysis")
    restore(archive, restored)
    assert not list(restored.rglob("checkpoint.pt"))
    args.directory = restored
    experiment.execute(args, lambda: Budget(1000))
    assert read_json(restored / "analysis/statistics.json") == summary

    import shutil

    from dora_spectral.reporting.export import export_experiment

    shared = export_experiment(root, reports=root.parent / "reports", user="teammate")
    assert (shared / "tuning/A-S/selection.json").exists()
    assert (shared / "provenance/source.tar.gz").exists()
    assert len(list((shared / "analysis/figures").rglob("*.png"))) == 12
    assert not list(shared.rglob("*.pt"))
    shutil.rmtree(root)
    shutil.rmtree(restored)
    args.directory = shared
    experiment.execute(args, lambda: Budget(1000))
    assert read_json(shared / "analysis/statistics.json") == summary


def test_confirmation_gate_and_partial_condition_execution(toy):
    args, prepared, examples = toy
    plan = experiment.initialize(args.directory, prepared, examples)
    with pytest.raises(FileNotFoundError):
        experiment.require_confirmations(args.directory, plan)
    args.command = "run"
    args.conditions = ["A-S"]
    args.seeds = [101]
    experiment.execute(args, lambda: Budget(1000))
    assert not (args.directory / "test").exists()
    assert (args.directory / "confirmation/A-S-s101/checkpoint.pt").exists()
    with pytest.raises(ValueError, match="all planned confirmation"):
        experiment.require_confirmations(args.directory, plan)


def test_ranking_is_deterministic_and_convergence_is_censored():
    records = [
        {"learning_rate": lr, "accuracy": 50, "answer_nll": nll}
        for lr, nll in [(1e-4, 2), (2e-5, 1), (1e-5, 1)]
    ]
    assert [row["learning_rate"] for row in tuning.ranked_candidates(records)] == [1e-5, 2e-5, 1e-4]
    rows = [
        {
            "condition": "D-S",
            "seed": 101,
            "measurement": "metamathqa-development",
            "metric": "answer_nll",
            "example_ids_json": "[1]",
            "step": step,
            "value": loss,
            "cumulative_supervised_tokens": step * 10,
            "training_seconds": step,
        }
        for step, loss in [(0, 2), (500, 1.7), (1000, 1.65)]
    ]
    reached, censored = convergence_rows(rows, [0.9, 0.8])
    assert reached["first_observed_step"] == 500
    assert not censored["reached"] and censored["first_observed_step"] is None


def test_interrupted_promotion_resumes_without_repeating_screen_or_metrics(toy, monkeypatch):
    args, prepared, examples = toy
    plan = experiment.initialize(args.directory, prepared, examples)
    original = math_metrics.score
    interrupted = False

    def score(*params):
        nonlocal interrupted
        output = params[4]
        if (
            "lr-1e-05" in output.parts
            and output.parent.name == "gsm8k-development"
            and output.name == "step-2"
            and not interrupted
        ):
            interrupted = True
            raise BudgetExpired()
        return original(*params)

    monkeypatch.setattr(math_metrics, "score", score)
    with pytest.raises(BudgetExpired):
        experiment.tune("A-S", prepared, examples, plan, args.directory, lambda: Budget(1000))
    root = args.directory / "tuning/A-S/lr-1e-05"
    checkpoint = torch.load(root / "checkpoint.pt", weights_only=False)
    assert checkpoint["step"] == 2
    meta_path = math_metrics.metric_path(root, "metamathqa-development", 2)
    saved = meta_path.read_bytes()
    selected = experiment.tune(
        "A-S", prepared, examples, plan, args.directory, lambda: Budget(1000)
    )
    assert selected["learning_rate"] == 2e-4
    assert saved == meta_path.read_bytes()
    assert [
        json.loads(line)["step"] for line in (root / "training.jsonl").read_text().splitlines()
    ] == [1, 2, 3]


def test_numerical_failures_are_recorded_but_infrastructure_errors_block_selection(
    toy, monkeypatch
):
    from dora_spectral.engine.training import NumericalFailure

    args, prepared, examples = toy
    plan = experiment.initialize(args.directory, prepared, examples)
    original = experiment.train_one

    def train_candidate(spec, *a, **kw):
        if spec.learning_rate == 2e-3:
            raise NumericalFailure("nonfinite loss")
        return original(spec, *a, **kw)

    monkeypatch.setattr(experiment, "train_one", train_candidate)
    selected = experiment.tune(
        "A-S", prepared, examples, plan, args.directory, lambda: Budget(1000)
    )
    assert selected["numerical_failures"] == [2e-3]
    assert selected["learning_rate"] == 2e-4

    def unavailable(*a, **kw):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(experiment, "train_one", unavailable)
    with pytest.raises(RuntimeError, match="out of memory"):
        experiment.tune("A-R", prepared, examples, plan, args.directory, lambda: Budget(1000))
    assert not (args.directory / "tuning/A-R/selection.json").exists()
    assert not list((args.directory / "tuning/A-R").glob("*/numerical-failure.json"))


def test_analysis_rejects_missing_scheduled_measurement(toy):
    from dora_spectral.reporting.tuned_math import measurement_rows

    args, prepared, examples = toy
    plan = experiment.initialize(args.directory, prepared, examples)
    root = args.directory / "confirmation/A-S-s101"
    path = math_metrics.metric_path(root, "metamathqa-development", 0)
    write_json(path, {"step": 0, "answer_nll": 1.0, "example_ids": [10]})
    with pytest.raises(ValueError, match="missing scheduled"):
        measurement_rows(args.directory, plan, {"A-S": {"learning_rate": 1e-4}})
