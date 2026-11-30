import json
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from support import saved_run, tiny_model, tiny_tokenizer

from dora_spectral import measurements as math_metrics
from dora_spectral import tracking as records
from dora_spectral import tuning
from dora_spectral.adapters.model import attach
from dora_spectral.common.io import read_json, write_json
from dora_spectral.runs import RunSpec
from dora_spectral.training import Budget, BudgetExpired, latest_checkpoint, train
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
    experiment.main(["run", "--model-size", "7b", "--dry-run"])
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["model"]["model"] == "Qwen/Qwen2.5-7B"
    assert comparison["conditions"] == ["A-S", "A-R", "D-S", "D-R", "E-S", "E-R", "L0", "D0"]
    assert comparison["confirmation_seeds"] == [606]
    assert comparison["stop_after_epochs"] == 1 and comparison["model"]["epochs"] == 3
    assert comparison["screening_runs"] == 0 and comparison["confirmation_runs"] == 8
    command = ["run", "--model-size", "7b", "--stop-after-epochs", "2"]
    experiment.main([*command, "--seeds", "101", "606", "--dry-run"])
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["stop_after_epochs"] == 2 and comparison["model"]["epochs"] == 3
    assert comparison["confirmation_seeds"] == [101, 606] and comparison["confirmation_runs"] == 16


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setattr(
        experiment,
        "SETTINGS",
        replace(
            experiment.SETTINGS,
            batch_size=2,
            microbatch_size=1,
        ),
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
        lambda *a: (tiny_model(), tiny_tokenizer()),
    )
    monkeypatch.setattr(experiment, "require_gpu", lambda: None)
    monkeypatch.setattr(experiment, "train_one", partial(experiment.train_one, device="cpu"))
    monkeypatch.setattr(experiment, "test_one", partial(experiment.test_one, device="cpu"))
    monkeypatch.setattr(records, "environment", lambda: {})
    monkeypatch.setattr(math_metrics, "answer_nll", lambda *a, **k: 1.0)

    def score(model, tokenizer, rows, config, root, budget, device):
        if "measurements" in root.parts:
            checkpoint = latest_checkpoint(root.parents[2])
            step = read_json(checkpoint / "trainer_state.json")["global_step"] if checkpoint else 0
            early = step <= 1
            count = {1e-5: (4 if early else 1), 2e-5: 3, 2e-4: (3 if early else 4), 2e-3: 0}[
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

    monkeypatch.setattr(math_metrics, "evaluate_gsm8k", score)
    monkeypatch.setattr(experiment, "score", score)
    monkeypatch.setattr(
        experiment,
        "prepare_test",
        lambda *a: ([dict(rows[0], id=i) for i in range(1319)], {"count": 1319}),
    )

    args = SimpleNamespace(
        command="run",
        directory=tmp_path,
        conditions=["A-S", "A-R"],
        seeds=[101, 202, 303],
        resamples=100,
    )
    return args, prepared, examples


@pytest.mark.parametrize("stop_after_epochs", [1, 2])
def test_7b_comparison_stops_at_requested_epoch_with_full_scheduler(
    toy, monkeypatch, stop_after_epochs
):
    from dora_spectral.reporting.report import selections

    args, _, _ = toy
    args.model_size = "7b"
    args.stop_after_epochs = stop_after_epochs
    args.conditions = list(experiment.LEARNING_RATES_7B)
    args.seeds = [606]
    monkeypatch.setattr(experiment, "tune", lambda *a: pytest.fail("7B repeated tuning"))
    experiment.execute(args, lambda: Budget(1000))
    plan = read_json(args.directory / "settings.json")
    assert plan["epoch_steps"] == 1 and plan["horizon"] == stop_after_epochs
    assert plan["config"]["epochs"] == 3 and plan["config"]["microbatch_size"] == 2
    assert plan["snapshot_steps"] == list(range(1, stop_after_epochs + 1))
    assert plan["conditions"] == args.conditions
    selected = selections(args.directory, plan)
    for condition, lr in experiment.LEARNING_RATES_7B.items():
        assert selected[condition] == {"learning_rate": lr, "gamma": 1.0}
        run = args.directory / "confirmation" / f"{condition}-s606"
        metadata = read_json(run / "run.json")
        assert metadata["config"]["model"] == "Qwen/Qwen2.5-7B"
        assert metadata["config"]["learning_rate"] == lr
        state = read_json(run / f"checkpoint-{stop_after_epochs}/trainer_state.json")
        assert (state["global_step"], state["max_steps"]) == (stop_after_epochs, 3)
        assert (args.directory / "test" / run.name / "metrics.json").is_file()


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
    assert plan["snapshot_steps"] == [1, 2, 3]
    assert not list((root / "tuning").glob("**/snapshots"))
    for snapshots in (root / "confirmation").glob("*/snapshots"):
        assert sorted(path.name for path in snapshots.iterdir()) == ["step-1", "step-2", "step-3"]
    assert len(list((root / "confirmation").glob("*/snapshots"))) == len(plan["conditions"]) * len(
        plan["confirmation_seeds"]
    )
    for condition in plan["conditions"]:
        selected = read_json(root / "tuning" / condition / "selection.json")
        assert selected["learning_rate"] == 2e-4
        assert read_json(root / "tuning" / condition / "promotions.json")["learning_rates"] == [
            1e-5,
            2e-4,
        ]
        assert len(selected["finalists"]) == 2
    selected_root = root / "tuning/A-R/lr-0.0002"
    checkpoint = saved_run(selected_root)
    reference = tiny_model()
    reference, _ = attach(reference, "A-R", 2, 1, 10)
    config = dict(experiment.SETTINGS.config(RunSpec(2, 10, "A-R", 2e-4, 1)), pad_id=0)
    train(
        reference,
        examples["train"],
        config,
        10,
        3,
        root / "reference",
        Budget(1000),
        {},
        "cpu",
        tokenizer=tiny_tokenizer(),
    )
    expected = saved_run(root / "reference")
    torch.testing.assert_close(checkpoint["model"], expected["model"], atol=0, rtol=0)
    torch.testing.assert_close(checkpoint["optimizer"], expected["optimizer"], atol=0, rtol=0)
    summary = read_json(root / "analysis/statistics.json")
    assert summary["selected_learning_rates"] == {"A-S": 2e-4, "A-R": 2e-4}
    assert summary["contrasts"]["delta_A"]["mean_pp"] == 0
    assert len(list((root / "analysis/figures").rglob("*.png"))) > 0
    metrics = list((root / "confirmation/A-S-s101/measurements").glob("*/step-*/metrics.json"))
    assert len(metrics) == 13
    meta = [read_json(path) for path in metrics if path.parents[1].name == "metamathqa-development"]
    assert all(row["count"] == 1 for row in meta)
    assert len({tuple(row["example_ids"]) for row in meta}) == 1
    full = read_json(
        math_metrics.metric_path(root / "confirmation/A-S-s101", "metamathqa-development-full", 3)
    )
    assert full["count"] == 2
    original = (root / "confirmation/A-S-s101/trainer_state.json").read_bytes()
    args.command = "confirm"
    monkeypatch.setattr(
        experiment, "train_one", lambda *a, **k: pytest.fail("completed run repeated")
    )
    experiment.execute(args, lambda: Budget(1000))
    assert original == (root / "confirmation/A-S-s101/trainer_state.json").read_bytes()
    args.command = "analyze"
    monkeypatch.setattr(
        experiment, "load_prepared", lambda *a: pytest.fail("analysis needs no training cache")
    )
    experiment.execute(args, lambda: Budget(1000))

    import shutil

    from dora_spectral.reporting.export import export_experiment

    shared = export_experiment(root, root.parent / "reports/teammate/metamathqa")
    assert (shared / "tuning/A-S/selection.json").exists()
    assert list((shared / "environments").glob("*.json"))
    assert not list(shared.rglob("*.tar.gz"))
    assert len(list((shared / "analysis/figures").rglob("*.png"))) > 0
    assert not list(shared.rglob("*.pt"))
    shutil.rmtree(root)
    args.directory = shared
    experiment.execute(args, lambda: Budget(1000))
    assert read_json(shared / "analysis/statistics.json") == summary

    import subprocess
    import sys

    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'transformers', 'peft', 'datasets'}:
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
from dora_spectral.reporting.__main__ import main
main(sys.argv[1:])
"""
    subprocess.run(
        [sys.executable, "-c", script, str(shared), "--resamples", "100"],
        check=True,
        capture_output=True,
        text=True,
        close_fds=False,
    )
    assert read_json(shared / "analysis/statistics.json") == summary


def test_condition_can_finish_and_test_independently(toy):
    args, prepared, examples = toy
    args.conditions = ["A-S"]
    args.seeds = [101]
    experiment.execute(args, lambda: Budget(1000))
    assert (args.directory / "test/A-S-s101/predictions.json").exists()
    assert not (args.directory / "confirmation/A-R-s101").exists()
    plan = read_json(args.directory / "settings.json")
    selected = experiment.selected_spec(args.directory, "A-S", 101)
    experiment.confirmation_checkpoint(selected, prepared, plan, args.directory)
    with pytest.raises(ValueError, match="completed confirmation"):
        experiment.confirmation_checkpoint(
            experiment.selected_spec(args.directory, "A-S", 202), prepared, plan, args.directory
        )


def test_ranking_is_deterministic():
    records = [
        {"learning_rate": lr, "accuracy": 50, "answer_nll": nll}
        for lr, nll in [(1e-4, 2), (2e-5, 1), (1e-5, 1)]
    ]
    assert [row["learning_rate"] for row in tuning.ranked_candidates(records)] == [1e-5, 2e-5, 1e-4]


def test_interrupted_promotion_resumes_without_repeating_screen_or_metrics(toy, monkeypatch):
    args, prepared, examples = toy
    plan = experiment.initialize(args.directory, prepared, examples)
    original = math_metrics.evaluate_gsm8k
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

    monkeypatch.setattr(math_metrics, "evaluate_gsm8k", score)
    with pytest.raises(BudgetExpired):
        experiment.tune("A-S", prepared, examples, plan, args.directory, lambda: Budget(1000))
    root = args.directory / "tuning/A-S/lr-1e-05"
    checkpoint = saved_run(root)
    assert checkpoint["step"] == 2
    meta_path = math_metrics.metric_path(root, "metamathqa-development", 2)
    saved = meta_path.read_bytes()
    selected = experiment.tune(
        "A-S", prepared, examples, plan, args.directory, lambda: Budget(1000)
    )
    assert selected["learning_rate"] == 2e-4
    assert saved == meta_path.read_bytes()
    assert [
        row["step"]
        for row in read_json(root / "trainer_state.json")["log_history"]
        if "loss" in row
    ] == [1, 2, 3]


def test_numerical_failures_are_recorded_but_infrastructure_errors_block_selection(
    toy, monkeypatch
):
    from dora_spectral.training import NumericalFailure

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


def test_promotion_can_overturn_the_screening_leader(tmp_path):
    """Screening ranks on one epoch; continuation must be allowed to pick another winner."""
    learning_rates = (1e-5, 2e-5, 2e-4, 5e-4, 2e-3)
    screen, horizon = 2, 6
    # The screening leader stalls while the runner-up keeps improving to the horizon.
    accuracy = {
        (1e-5, screen): 60,
        (2e-5, screen): 55,
        (2e-4, screen): 40,
        (5e-4, screen): 30,
        (2e-3, screen): 10,
        (1e-5, horizon): 61,
        (2e-5, horizon): 80,
    }
    attempts = []

    def result_path(root, step):
        return root / f"step-{step}" / "metrics.json"

    def run_candidate(learning_rate, target_step):
        attempts.append((learning_rate, target_step))
        root = tuning.candidate_directory(tmp_path, learning_rate)
        write_json(
            result_path(root, target_step),
            {"accuracy": accuracy[(learning_rate, target_step)], "answer_nll": 1.0},
        )
        write_json(root / "status.json", {"status": "complete"})
        write_json(root / "training-summary.json", {"completed_steps": target_step})

    selected = tuning.tune_condition(
        tmp_path,
        condition="A-S",
        learning_rates=learning_rates,
        screen_step=screen,
        horizon=horizon,
        study_sha256="study",
        run_candidate=run_candidate,
        result_path=result_path,
    )
    assert read_json(tmp_path / "promotions.json")["learning_rates"] == [1e-5, 2e-5]
    assert selected["learning_rate"] == 2e-5
    assert [row["learning_rate"] for row in selected["finalists"]] == [2e-5, 1e-5]
    assert not selected["boundary"]
    # Every candidate is screened once; only the promoted pair continues to the horizon.
    assert attempts == [(lr, screen) for lr in learning_rates] + [
        (1e-5, horizon),
        (2e-5, horizon),
    ]
