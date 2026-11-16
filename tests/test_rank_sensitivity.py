import json
from dataclasses import asdict, replace
from functools import partial

import pytest
from support import tiny_model, tiny_tokenizer

from dora_spectral.common.io import read_json, write_json
from dora_spectral.runs import RunSpec
from dora_spectral.training import Budget, latest_checkpoint, train
from experiments import rank_sensitivity as experiment


def test_plan_preserves_fixed_recipe():
    assert experiment.TRAINING_DATA == experiment.EVALUATION_DATA
    assert experiment.TRAINING_DATA.sample_size is None
    assert experiment.SETTINGS.epochs == 3
    assert experiment.LEARNING_RATE == 1e-4 and experiment.GAMMA == 1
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


def test_saved_measurement_plan_records_ids_and_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "record_environment", lambda path: None)
    config = experiment.training_config(experiment.run_plan([4])[0])
    examples = {"train": [{}], "development": [{"id": i} for i in range(500)]}
    kwargs = dict(seeds=experiment.SEEDS, epoch_counts=experiment.MEASUREMENTS.epoch_counts)
    settings = experiment.initialize(
        tmp_path, config, {"examples_sha256": "data"}, examples, **kwargs
    )
    plan = settings["measurement_plans"]["confirmation"]
    assert plan["gsm8k-development"]["counts"] == {"1": 128, "2": 128, "3": 500}
    assert plan["gsm8k-development-subset"]["example_ids"] == list(range(128))
    assert settings["schema_version"] == 4
    with pytest.raises(ValueError, match="saved settings"):
        experiment.initialize(
            tmp_path, dict(config, max_length=2048), {"examples_sha256": "data"}, examples, **kwargs
        )


@pytest.mark.parametrize(
    "checkpoint_kind", ["missing", "incomplete", "wrong_step", "wrong_identity"]
)
def test_nonbase_checkpoint_rejected_before_official_test_access(
    tmp_path, monkeypatch, checkpoint_kind
):
    spec = RunSpec(2, 101, "D-R", 1e-4, 1)
    config = experiment.SETTINGS.config(spec)
    settings = {"config": config, "horizon": 3, "measurement_plans": {"confirmation": {}}}
    path = tmp_path / "settings.json"
    write_json(path, settings)
    checkpoint = tmp_path / "confirmation" / spec.name / "checkpoint-2"
    if checkpoint_kind != "missing":
        checkpoint.mkdir(parents=True)
        write_json(
            checkpoint.parent / "status.json",
            {"status": "complete" if checkpoint_kind != "incomplete" else "interrupted"},
        )
        write_json(
            checkpoint / "trainer_state.json",
            {"global_step": 2 if checkpoint_kind == "wrong_step" else 3},
        )
        metadata = experiment.metadata_for(config, spec, {"examples_sha256": "data"}, path)
        metadata["measurement_plan"] = {}
        write_json(
            checkpoint.parent / "run.json", metadata if checkpoint_kind != "wrong_identity" else {}
        )
        monkeypatch.setattr(
            experiment, "load_components", lambda c: (tiny_model(), tiny_tokenizer())
        )
    else:
        monkeypatch.setattr(
            experiment,
            "load_components",
            lambda *a: pytest.fail("model loaded before checkpoint check"),
        )
    monkeypatch.setattr(
        experiment, "prepare_test", lambda *a: pytest.fail("official test accessed")
    )
    with pytest.raises(ValueError, match="checkpoint|complete"):
        experiment.test_one(
            spec,
            {"examples_sha256": "data"},
            settings,
            tmp_path,
            tmp_path / "test",
            Budget(1000),
            checkpoint=checkpoint if checkpoint_kind != "missing" else None,
            settings_path=path,
        )


def test_one_condition_can_train_and_test_without_other_conditions(tmp_path, monkeypatch):
    from dora_spectral import measurements, tracking

    settings = replace(experiment.SETTINGS, batch_size=2, microbatch_size=1)
    monkeypatch.setattr(experiment, "SETTINGS", settings)
    monkeypatch.setattr(tracking, "environment", lambda: {})
    monkeypatch.setattr(experiment, "load_components", lambda c: (tiny_model(), tiny_tokenizer()))
    monkeypatch.setattr(experiment, "train", partial(train, device="cpu"))
    monkeypatch.setattr(
        experiment, "evaluation_callback", partial(measurements.evaluation_callback, device="cpu")
    )
    monkeypatch.setattr(measurements, "answer_nll", lambda *a, **k: 1.0)
    rows = [{"id": i, "input_ids": [1, 2, 3], "labels": [-100, 2, 3]} for i in range(2)]
    examples = {"train": rows, "development": rows}
    prepared = {"examples_sha256": "data"}
    config = settings.config(RunSpec(2, 101, "D-R", 1e-4, 1))
    manifest = experiment.initialize(
        tmp_path, config, prepared, examples, seeds=experiment.SEEDS, epoch_counts=(128, 128, 500)
    )

    def generation(model, tokenizer, rows, config, root, budget, device="cuda"):
        write_json(
            root / "predictions.json",
            [dict(id=r["id"], correct=True, truncated=False, parsed="4") for r in rows],
        )
        return {"count": len(rows), "accuracy": 100, "decoding": {"do_sample": False}}

    monkeypatch.setattr(measurements, "evaluate_gsm8k", generation)
    root = tmp_path / "confirmation/D-R-s101"
    spec = RunSpec(2, 101, "D-R", 1e-4, 1)
    result = experiment.train_one(
        spec,
        examples,
        prepared,
        tmp_path,
        root,
        Budget(1000),
        settings_path=tmp_path / "settings.json",
    )
    assert result["completed_steps"] == 3
    monkeypatch.setattr(experiment, "prepare_test", lambda *a: (rows, {"count": 2}))
    monkeypatch.setattr(experiment, "score", lambda *a: {"count": len(rows), "accuracy": 100})
    result = experiment.test_one(
        spec,
        prepared,
        manifest,
        tmp_path,
        tmp_path / "test/D-R-s101",
        Budget(1000),
        checkpoint=latest_checkpoint(root),
        settings_path=tmp_path / "settings.json",
    )
    assert result["count"] == 2
    assert read_json(tmp_path / "test/D-R-s101/status.json")["status"] == "complete"
    assert not (tmp_path / "confirmation/A-S-s101").exists()
