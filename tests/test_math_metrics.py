import pytest

from dora_spectral import measurements as metrics
from dora_spectral.common.io import read_json, write_json
from dora_spectral.measurements.metamathqa import accuracy_steps, measurement_plan
from dora_spectral.training import BudgetExpired


def test_accuracy_schedule_uses_completed_updates_and_epoch_boundaries():
    assert accuracy_steps(3125, 3) == sorted({0, 100, *range(1000, 9376, 1000), 3125, 6250, 9375})
    assert accuracy_steps(20, 3) == [0, 20, 40, 60]


@pytest.fixture
def measurements(tmp_path, monkeypatch):
    calls = {"full": [], "subset": [], "loss": []}
    rows = [{"id": i, "input_ids": [1, 2, 3], "labels": [-100, 2, 3]} for i in range(500)]

    def generation(model, tokenizer, subset, config, directory, budget, device):
        calls["subset" if directory.parent.name.endswith("-subset") else "full"].append(
            directory.name
        )
        predictions = [
            {"id": row["id"], "correct": row["id"] % 2 == 0, "truncated": False, "parsed": "4"}
            for row in subset
        ]
        write_json(directory / "predictions.json", predictions)
        return {
            "accuracy": 100 * sum(row["correct"] for row in predictions) / len(subset),
            "decoding": {"do_sample": False, "max_new_tokens": 512},
            "truncation_rate": 0,
            "parse_failure_rate": 0,
        }

    def loss(model, selected, *args, **kwargs):
        calls["loss"].append([row["id"] for row in selected])
        return 1.0

    monkeypatch.setattr(metrics, "evaluate_gsm8k", generation)
    monkeypatch.setattr(metrics, "answer_nll", loss)
    plan = measurement_plan(200, 3, rows, rows, confirmation=True, subset_size=5)
    steps, measure = metrics.evaluation_callback(
        None,
        None,
        datasets={"gsm8k": rows, "metamathqa": rows},
        plan=plan,
        config={},
        directory=tmp_path,
        budget=None,
        device="cpu",
    )
    return (
        tmp_path,
        calls,
        steps,
        measure,
        {"cumulative_examples": 100, "cumulative_input_tokens": 200},
    )


def test_subset_reuses_predictions_and_saved_plan_controls_every_measurement(measurements):
    root, calls, steps, measure, progress = measurements
    assert steps == [0, 100, 200, 400, 500, 600]
    for step in steps:
        measure(step, progress)
    assert calls["full"] == ["step-0", "step-200", "step-400", "step-600"]
    assert calls["subset"] == ["step-100"]
    meta = [
        read_json(path)
        for path in (root / "measurements/metamathqa-development").glob("*/metrics.json")
    ]
    assert len({tuple(row["example_ids"]) for row in meta}) == 1
    assert all(row["count"] == 5 and row["loss_unit"] == "nats_per_answer_token" for row in meta)
    for step in (0, 100, 200, 400, 600):
        metric = read_json(metrics.metric_path(root, "gsm8k-development-subset", step))
        assert metric["example_ids"] == list(range(128)) and metric["accuracy"] == 50
        assert metric["cumulative_input_tokens"] == 200
        assert "training_seconds" not in metric
        if step != 100:
            assert metric["reused_from"].endswith(f"step-{step}/metrics.json")
    measure(600, progress)
    assert len(calls["full"]) == 4 and len(calls["subset"]) == 1


def test_interrupted_accuracy_retries_without_repeating_completed_records(
    measurements, monkeypatch
):
    root, calls, _, measure, progress = measurements
    measure(0, progress)
    original = metrics.evaluate_gsm8k
    monkeypatch.setattr(
        metrics, "evaluate_gsm8k", lambda *a: (_ for _ in ()).throw(BudgetExpired())
    )
    with pytest.raises(BudgetExpired):
        measure(100, progress)
    with pytest.raises(ValueError, match="missing gsm8k-development-subset"):
        measure(200, progress)
    monkeypatch.setattr(metrics, "evaluate_gsm8k", original)
    measure(100, progress)
    assert calls["full"] == ["step-0"]
    assert read_json(metrics.metric_path(root, "gsm8k-development-subset", 100))["accuracy"] == 50
