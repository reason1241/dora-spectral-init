"""Shared reports contain everything needed for offline analysis, without training state."""

import json
import subprocess
import sys

import pytest

from dora_spectral.common.io import read_json, write_json
from dora_spectral.evaluation import evaluate_run
from dora_spectral.reporting.export import export_experiment
from dora_spectral.tracking import record_environment
from dora_spectral.training import Budget, BudgetExpired


def test_export_refreshes_evidence_and_preserves_other_conditions(tmp_path):
    source, shared = tmp_path / "outputs", tmp_path / "reports"
    write_json(source / "settings.json", {"conditions": ["A-S", "A-R"]})
    write_json(source / "environment.json", {"git_commit": "abc"})
    write_json(source / "tuning/A-S/selection.json", {"learning_rate": 1e-4})
    write_json(source / "confirmation/A-S-s101/run.json", {"condition": "A-S"})
    write_json(source / "confirmation/A-S-s101/measurements/metrics.json", {"accuracy": 50})
    write_json(source / "test/A-S-s101/predictions.json", [{"id": 0, "correct": True}])
    write_json(source / "data/training.json", [{"input_ids": [1, 2]}])
    (source / "confirmation/A-S-s101/checkpoint.pt").write_bytes(b"weights")
    (source / "analysis").mkdir()
    (source / "analysis/accuracy.png").write_bytes(b"figure")
    export_experiment(source, shared)
    assert not (shared / "data").exists()
    assert not list(shared.rglob("*.pt"))
    for path in source.rglob("*"):
        if path.is_file() and "data" not in path.parts and path.suffix != ".pt":
            if path.name != "environment.json":
                assert (shared / path.relative_to(source)).read_bytes() == path.read_bytes()
    write_json(shared / "confirmation/A-R-s101/run.json", {"condition": "A-R"})
    write_json(source / "confirmation/A-S-s101/measurements/metrics.json", {"accuracy": 75})
    export_experiment(source, shared)
    assert (shared / "confirmation/A-R-s101/run.json").exists()
    assert read_json(shared / "confirmation/A-S-s101/measurements/metrics.json")["accuracy"] == 75
    write_json(source / "settings.json", {"conditions": ["D-S"]})
    with pytest.raises(ValueError, match="different experiment"):
        export_experiment(source, shared)
    assert read_json(shared / "settings.json")["conditions"] == ["A-S", "A-R"]


def test_export_cli_needs_no_training_libraries(tmp_path):
    source, target = tmp_path / "source", tmp_path / "shared"
    write_json(source / "settings.json", {"rank": 16})
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'transformers', 'peft', 'numpy'}:
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
from dora_spectral.reporting.export import main
main(sys.argv[1:])
"""
    subprocess.run(
        [sys.executable, "-c", script, str(source), str(target)],
        check=True,
        capture_output=True,
        text=True,
        close_fds=False,
    )
    assert read_json(target / "settings.json") == {"rank": 16}


@pytest.mark.parametrize("outcome", ["complete", "interrupted", "failed"])
def test_run_status_is_independent_of_reporting(tmp_path, monkeypatch, outcome):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("dora_spectral.tracking.environment", lambda: {"host": "test"})

    def evaluate(*args):
        if outcome == "interrupted":
            raise BudgetExpired()
        if outcome == "failed":
            raise RuntimeError("evaluation failed")
        return {"accuracy": 50}

    directory = tmp_path / "outputs/test"
    if outcome == "failed":
        with pytest.raises(RuntimeError, match="evaluation failed"):
            evaluate_run(
                object(),
                [],
                evaluate=evaluate,
                directory=directory,
                budget=Budget(1000),
                metadata={},
            )
    else:
        if outcome == "interrupted":
            with pytest.raises(BudgetExpired):
                evaluate_run(
                    object(),
                    [],
                    evaluate=evaluate,
                    directory=directory,
                    budget=Budget(1000),
                    metadata={},
                )
        else:
            assert evaluate_run(
                object(),
                [],
                evaluate=evaluate,
                directory=directory,
                budget=Budget(1000),
                metadata={},
            ) == {"accuracy": 50}
    status = read_json(directory / "status.json")
    assert status["status"] == outcome
    invocation = json.loads((directory / "invocations.jsonl").read_text())
    assert invocation["status"] == status["status"]
    assert not (tmp_path / "reports").exists()


def test_environment_is_recorded_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "dora_spectral.tracking.environment", lambda: calls.append(1) or {"git_commit": "abc"}
    )
    record_environment(tmp_path)
    record_environment(tmp_path)
    assert calls == [1]
    assert read_json(tmp_path / "environment.json") == {"git_commit": "abc"}


def test_export_omits_trainer_checkpoints_including_their_json_files(tmp_path):
    source, shared = tmp_path / "outputs", tmp_path / "reports"
    write_json(source / "settings.json", {"experiment": "metamathqa"})
    write_json(
        source / "confirmation/A-S-s101/checkpoint-500/trainer_state.json", {"global_step": 500}
    )
    write_json(source / "confirmation/A-S-s101/checkpoint-500/config.json", {"model_type": "qwen2"})
    write_json(source / "confirmation/A-S-s101/status.json", {"status": "complete"})
    write_json(source / "confirmation/A-S-s101/snapshots/step-1/adapter_config.json", {"r": 16})
    export_experiment(source, shared)
    assert not list(shared.rglob("checkpoint-*"))
    assert not list(shared.rglob("snapshots"))
    assert read_json(shared / "confirmation/A-S-s101/status.json")["status"] == "complete"


@pytest.mark.parametrize("order", [("alice", "bob"), ("bob", "alice")])
def test_export_merge_preserves_producer_context_in_both_orders(tmp_path, order):
    destination = tmp_path / "shared"
    for name in order:
        root = tmp_path / name
        write_json(root / "settings.json", {"rank": 16})
        write_json(root / "environment.json", {"host": name})
        run = root / "test" / name
        write_json(run / "run.json", {"condition": name})
        write_json(run / "status.json", {"status": "complete"})
        write_json(run / "environment.json", {"host": name})
        write_json(run / "predictions.json", [{"correct": True}])
        export_experiment(root, destination)
    assert {read_json(path)["host"] for path in (destination / "environments").glob("*.json")} == {
        "alice",
        "bob",
    }
    assert all((destination / "test" / name / "predictions.json").exists() for name in order)
    assert all(
        len(list((destination / "test" / name / "environments").glob("*.json"))) == 1
        for name in order
    )


def test_conflicting_completed_result_is_rejected_before_copy(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    run = source / "test/A-S-s1"
    write_json(source / "settings.json", {"rank": 16})
    write_json(run / "run.json", {"condition": "A-S"})
    write_json(run / "status.json", {"status": "complete"})
    write_json(run / "predictions.json", [{"correct": True}])
    (run / "invocations.jsonl").write_text(
        json.dumps({"status": "complete", "environment": {"host": "alice"}}) + "\n"
    )
    export_experiment(source, target)
    write_json(run / "predictions.json", [{"correct": False}])
    write_json(source / "new.json", {"must_not": "copy"})
    with pytest.raises(ValueError, match="conflicting completed"):
        export_experiment(source, target)
    assert not (target / "new.json").exists()
    assert read_json(target / "test/A-S-s1/predictions.json") == [{"correct": True}]
    write_json(run / "status.json", {"status": "interrupted"})
    (run / "invocations.jsonl").write_text(
        json.dumps({"status": "interrupted", "environment": {"host": "bob"}}) + "\n"
    )
    export_experiment(source, target)
    assert read_json(target / "test/A-S-s1/status.json")["status"] == "complete"

    contexts = [
        json.loads(line)["environment"]["host"]
        for line in (target / "test/A-S-s1/invocations.jsonl").read_text().splitlines()
    ]
    assert set(contexts) == {"alice", "bob"}


@pytest.mark.parametrize("name", ["selection.json", "promotions.json"])
def test_export_rejects_changed_scientific_decisions(tmp_path, name):
    source, target = tmp_path / "source", tmp_path / "target"
    write_json(source / "settings.json", {"rank": 16})
    path = source / "tuning/A-S" / name
    write_json(path, {"learning_rates": [0.001]})
    export_experiment(source, target)
    write_json(path, {"learning_rates": [0.01]})
    with pytest.raises(ValueError, match="different experiment"):
        export_experiment(source, target)


def test_export_keeps_data_policy_without_tokenized_examples(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    write_json(source / "data/prepared.json", {"dataset": "MetaMathQA", "count": 100000})
    write_json(source / "data/test-prepared.json", {"dataset": "GSM8K", "count": 1319})
    write_json(source / "data/train/dataset_info.json", {"features": ["input_ids"]})
    export_experiment(source, target)
    assert read_json(target / "data/prepared.json")["count"] == 100000
    assert read_json(target / "data/test-prepared.json")["count"] == 1319
    assert not (target / "data/train").exists()
