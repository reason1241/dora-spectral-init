import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dora_spectral.engine.training import BudgetExpired
from dora_spectral.reporting.export import export_experiment, export_run, export_runs
from dora_spectral.workflows import records


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("dora_spectral.reporting.export.getpass.getuser", lambda: "mchoi345")

    def create(name="A-S-s0"):
        directory = tmp_path / "runs" / "h100-check" / name
        write_json(
            directory / "run.json",
            {
                "condition": name.split("-s")[0],
                "seed": 0,
                "config": {"rank": 16, "learning_rate": 1e-4, "gamma": 1},
                "source_sha256": {"model.py": "original-source-hash"},
            },
        )
        (directory / "training.jsonl").write_text('{"step": 100, "answer_nll": 0.5}\n')
        (directory / "invocations.jsonl").write_text('{"status": "complete", "seconds": 12}\n')
        write_json(directory / "pilot-step-100" / "metrics.json", {"count": 32, "accuracy": 50})
        write_json(directory / "pilot-step-100" / "predictions.json", [{"id": 7, "correct": True}])
        (directory / "checkpoint.pt").write_bytes(b"checkpoint stays on cluster")
        (directory / "weights.safetensors").write_bytes(b"model weights")
        return directory

    return create


def test_export_copies_evidence_verbatim_and_retains_raw_files(candidate, tmp_path):
    source = candidate()
    destination = export_run(source)
    assert destination == tmp_path / "reports" / "mchoi345" / "h100-check" / source.name
    for path in source.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".jsonl"}:
            assert (destination / path.relative_to(source)).read_bytes() == path.read_bytes()
    assert (source / "checkpoint.pt").exists()
    assert not (destination / "checkpoint.pt").exists()
    assert not (destination / "weights.safetensors").exists()
    assert not (destination / "README.md").exists()
    assert not (destination / "summary.json").exists()


def test_interrupted_evidence_is_preserved_without_parsing_logs(candidate):
    source = candidate()
    write_json(source / "status.json", {"status": "interrupted", "target_steps": 609})
    with (source / "training.jsonl").open("a") as handle:
        handle.write('{"step":')
    destination = export_run(source)
    assert (destination / "training.jsonl").read_bytes() == (source / "training.jsonl").read_bytes()
    assert json.loads((destination / "status.json").read_text())["status"] == "interrupted"


def test_batch_export_can_be_updated_without_losing_other_runs(candidate):
    first = candidate()
    second = candidate("D-R-s0")
    outputs = export_runs(first.parent)
    assert len(outputs) == 2
    write_json(first / "pilot-step-609" / "metrics.json", {"count": 500, "accuracy": 70})
    destination = export_run(first)
    assert (destination / "pilot-step-100" / "metrics.json").exists()
    assert (destination / "pilot-step-609" / "metrics.json").exists()
    assert (outputs[1] / "run.json").exists()
    assert (second / "checkpoint.pt").exists()


def test_export_refuses_to_mix_different_experiments(candidate):
    source = candidate()
    export_run(source)
    metadata = json.loads((source / "run.json").read_text())
    metadata["config"]["learning_rate"] = 0.01
    write_json(source / "run.json", metadata)
    with pytest.raises(ValueError, match="different experiment"):
        export_run(source)


def test_copy_cli_works_without_model_dependencies(candidate):
    source = candidate()
    package_root = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dora_spectral.reporting.export",
            "--runs",
            str(source.parent),
            "--user",
            "mchoi345",
        ],
        env={**os.environ, "PYTHONPATH": str(package_root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Experiment evidence:" in result.stdout
    assert (source.parents[2] / "reports" / "mchoi345" / "h100-check" / source.name).is_dir()


def test_recorded_execution_user_and_explicit_override(candidate, tmp_path):
    source = candidate()
    write_json(source / "status.json", {"environment": {"user": "teammate"}})
    assert export_run(source) == tmp_path / "reports" / "teammate" / "h100-check" / source.name
    assert export_run(source, user="mchoi345") == (
        tmp_path / "reports" / "mchoi345" / "h100-check" / source.name
    )


def test_execution_user_survives_missing_status_and_partial_invocation(candidate, tmp_path):
    source = candidate()
    (source / "invocations.jsonl").write_text('{"environment": {"user": "teammate"}}\n{"status":')
    assert export_run(source) == tmp_path / "reports" / "teammate" / "h100-check" / source.name


@pytest.mark.parametrize("user", ["", ".", "..", "../teammate", "team/name", "team\\name"])
def test_user_is_a_single_directory_component(candidate, user):
    with pytest.raises(ValueError, match="path component"):
        export_run(candidate(), user=user)


def test_external_run_names_do_not_collide(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = tmp_path / "cluster-a" / "candidate"
    second = tmp_path / "cluster-b" / "candidate"
    for directory in (first, second):
        write_json(directory / "run.json", {"condition": "A-S"})
    assert export_run(first) != export_run(second)


def test_empty_source_and_nested_destination_are_rejected(candidate, tmp_path):
    with pytest.raises(ValueError, match="no run.json"):
        export_runs(tmp_path / "missing")
    source = candidate()
    with pytest.raises(ValueError, match="separate"):
        export_run(source, reports=source)


@pytest.mark.parametrize("outcome", ["complete", "interrupted", "failed"])
def test_runner_exports_each_outcome(tmp_path, monkeypatch, outcome):
    pytest.importorskip("peft")
    from transformers import AutoTokenizer

    from dora_spectral.workflows import experiment

    monkeypatch.chdir(tmp_path)
    config = {
        "attention_backend": "sdpa",
        "gradient_checkpointing": False,
        "model": "test-model",
        "dataset": "test-data",
        "model_revision": "model-revision",
        "dataset_revision": "data-revision",
        "max_length": 16,
        "batch_size": 1,
        "epochs": 3,
        "rank": 2,
    }
    data = tmp_path / "runs" / "data"
    write_json(data / "examples.json", {"train": [{}], "pilot": [{}]})
    write_json(
        data / "prepared.json",
        {
            "config": config,
            "model_revision": config["model_revision"],
            "dataset_revision": config["dataset_revision"],
            "examples_sha256": hashlib.sha256((data / "examples.json").read_bytes()).hexdigest(),
        },
    )
    monkeypatch.setattr(experiment.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(experiment.torch.cuda, "is_bf16_supported", lambda **kwargs: True)
    monkeypatch.setattr(experiment.signal, "signal", lambda *args: None)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "test-version")
    monkeypatch.setattr(
        records,
        "environment",
        lambda: {"git_commit": "run-commit", "user": "mchoi345"},
    )
    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(eos_token="eos", pad_token_id=0),
    )
    monkeypatch.setattr(experiment, "load_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(experiment, "attach", lambda *args: {"layers": []})

    def training(*args):
        if outcome == "interrupted":
            raise BudgetExpired()
        if outcome == "failed":
            raise RuntimeError("training failed")

    monkeypatch.setattr(experiment, "train", training)
    monkeypatch.setattr(experiment, "answer_nll", lambda *args: 0.5)
    monkeypatch.setattr(experiment, "evaluate", lambda *args: {"count": 1, "accuracy": 0})
    directory = tmp_path / "runs" / "h100-check" / "A-S-s0"
    args = SimpleNamespace(
        data=data,
        directory=directory,
        condition="A-S",
        seed=0,
        lr=1e-4,
        gamma=1,
        steps=1,
        seconds=3600,
        split="pilot",
        evaluation_count=1,
    )
    if outcome == "failed":
        with pytest.raises(RuntimeError, match="training failed"):
            experiment.run(args, config)
    else:
        assert experiment.run(args, config) == (0 if outcome == "complete" else 1)
    exported = tmp_path / "reports/mchoi345/h100-check/A-S-s0"
    assert (exported / "status.json").exists()
    status = json.loads((directory / "status.json").read_text())
    assert status["status"] == outcome
    assert status["environment"]["git_commit"] == "run-commit"
    assert status["environment"]["user"] == "mchoi345"
    if outcome == "failed":
        assert status["error"]["message"] == "training failed"
    assert json.loads((directory / "invocations.jsonl").read_text()) == status
    assert (exported / "invocations.jsonl").read_bytes() == (
        directory / "invocations.jsonl"
    ).read_bytes()


@pytest.mark.parametrize("outcome", ["complete", "interrupted", "failed"])
def test_session_exports_entire_experiment_on_exit(tmp_path, monkeypatch, outcome):
    from dora_spectral.workflows.execution import session

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("dora_spectral.reporting.export.getpass.getuser", lambda: "teammate")
    source = tmp_path / "outputs/math"

    def execute():
        with session(source, 1):
            write_json(source / "settings.json", {"conditions": ["A-S", "A-R"]})
            write_json(source / "tuning/A-S/selection.json", {"learning_rate": 0.001})
            write_json(source / "confirmation/A-S-s101/run.json", {"condition": "A-S"})
            write_json(source / "confirmation/A-S-s101/status.json", {"status": outcome})
            write_json(source / "confirmation/A-S-s101/measurements/metrics.json", {"loss": 1})
            write_json(source / "test/A-S-s101/predictions.json", [{"id": 0, "correct": True}])
            write_json(source / "data/prepared.json", {"dataset_revision": "pinned"})
            write_json(source / "data/training.json", [{"input_ids": [1, 2]}])
            (source / "confirmation/A-S-s101/checkpoint.pt").write_bytes(b"weights")
            (source / "analysis").mkdir()
            (source / "analysis/seed-results.csv").write_text("condition,accuracy\nA-S,100\n")
            (source / "analysis/figure.png").write_bytes(b"figure")
            (source / "provenance").mkdir()
            (source / "provenance/source.tar.gz").write_bytes(b"snapshot")
            if outcome != "complete":
                raise RuntimeError(outcome)

    if outcome == "complete":
        execute()
    else:
        with pytest.raises(RuntimeError, match=outcome):
            execute()
    shared = tmp_path / "reports/teammate/math"
    expected = [
        "settings.json",
        "tuning/A-S/selection.json",
        "confirmation/A-S-s101/run.json",
        "confirmation/A-S-s101/status.json",
        "confirmation/A-S-s101/measurements/metrics.json",
        "test/A-S-s101/predictions.json",
        "data/prepared.json",
        "analysis/seed-results.csv",
        "analysis/figure.png",
        "provenance/source.tar.gz",
    ]
    for relative in expected:
        assert (shared / relative).read_bytes() == (source / relative).read_bytes()
    assert not (shared / "data/training.json").exists()
    assert not list(shared.rglob("*.pt"))
    assert not (shared / "experiment.lock").exists()
    # Other teammates' reports and earlier conditions remain untouched on refresh.
    write_json(shared / "confirmation/A-R-s101/run.json", {"condition": "A-R"})
    export_experiment(source, user="teammate")
    assert (shared / "confirmation/A-R-s101/run.json").exists()
    assert export_experiment(shared) == shared
    write_json(source / "settings.json", {"conditions": ["changed"]})
    with pytest.raises(ValueError, match="different experiment"):
        export_experiment(source, user="teammate")
