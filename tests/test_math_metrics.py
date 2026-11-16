import pytest

from dora_spectral.common.io import read_json, write_json
from dora_spectral.engine.training import BudgetExpired
from dora_spectral.workflows import math_metrics


def test_accuracy_schedule_uses_completed_updates_and_epoch_boundaries():
    assert math_metrics.accuracy_steps(3125, 3) == sorted(
        {
            0,
            100,
            *range(1000, 9376, 1000),
            3125,
            6250,
            9375,
        }
    )
    assert math_metrics.accuracy_steps(20, 3) == [0, 20, 40, 60]


@pytest.fixture
def measurements(tmp_path, monkeypatch):
    calls = {"full": [], "subset": [], "loss": []}
    rows = [{"id": i, "input_ids": [1, 2, 3], "labels": [-100, 2, 3]} for i in range(500)]

    def generation(model, tokenizer, subset, config, directory, budget, device):
        predictions = [
            {"id": row["id"], "correct": row["id"] % 2 == 0, "truncated": False, "parsed": "4"}
            for row in subset
        ]
        write_json(directory / "predictions.json", predictions)
        return {
            "accuracy": 100 * sum(row["correct"] for row in predictions) / len(subset),
            "decoding": {"do_sample": False, "max_new_tokens": 512},
            "seconds": 1,
            "truncation_rate": 0,
            "parse_failure_rate": 0,
        }

    def full(*args):
        calls["full"].append(args[4].name)
        return dict(generation(*args), answer_nll=1.0)

    def subset(*args):
        calls["subset"].append(args[4].name)
        return generation(*args)

    def loss(model, selected, *args):
        calls["loss"].append([row["id"] for row in selected])
        return 1.0

    monkeypatch.setattr(math_metrics, "score", full)
    monkeypatch.setattr(math_metrics, "evaluate_gsm8k", subset)
    monkeypatch.setattr(math_metrics, "answer_nll", loss)
    steps, measure = math_metrics.evaluation_callback(
        None,
        None,
        train_rows=rows[:400],
        metamath_rows=rows,
        gsm_rows=rows,
        config={"batch_size": 2, "epochs": 3},
        directory=tmp_path,
        budget=None,
        subset_size=5,
        gsm_accuracy_steps=math_metrics.accuracy_steps(200, 3),
        device="cpu",
    )
    progress = {
        "seconds": 10,
        "phase_seconds": {"training": 8},
        "cumulative_examples": 100,
        "cumulative_supervised_tokens": 200,
    }
    return tmp_path, calls, steps, measure, progress


def test_subset_accuracy_reuses_full_predictions_and_preserves_loss_schedule(measurements):
    root, calls, steps, measure, progress = measurements
    assert steps == [0, 100, 200, 400, 500, 600]
    for step in steps:
        measure(step, progress)
    assert calls["full"] == ["step-0", "step-200", "step-400", "step-600"]
    assert calls["subset"] == ["step-100"]
    assert len(calls["loss"]) == 6  # five subset losses and one full loss
    assert all(selected == calls["loss"][0] for selected in calls["loss"][:-1])
    assert len(calls["loss"][-1]) == 500
    assert not math_metrics.metric_path(root, "metamathqa-development", 100).exists()
    assert not math_metrics.metric_path(root, "gsm8k-development-subset", 500).exists()
    for step in (0, 100, 200, 400, 600):
        metric = read_json(math_metrics.metric_path(root, "gsm8k-development-subset", step))
        assert metric["example_ids"] == list(range(128))
        assert metric["accuracy"] == 50
        assert "answer_nll" not in metric
        assert metric["step"] == step and metric["count"] == 128
        assert metric["training_seconds"] == 8
        assert metric["cumulative_supervised_tokens"] == 200
        if step in (0, 200, 400, 600):
            assert metric["reused_from"].endswith(f"step-{step}/metrics.json")
            assert metric["evaluation_seconds"] == 0
    measure(600, progress)
    assert len(calls["full"]) == 4 and len(calls["subset"]) == 1


def test_interrupted_accuracy_is_retried_without_repeating_completed_measurements(
    measurements,
    monkeypatch,
):
    root, calls, _, measure, progress = measurements
    measure(0, progress)
    original = math_metrics.evaluate_gsm8k

    def interrupted(*args):
        raise BudgetExpired()

    monkeypatch.setattr(math_metrics, "evaluate_gsm8k", interrupted)
    with pytest.raises(BudgetExpired):
        measure(100, progress)
    with pytest.raises(ValueError, match="missing gsm8k-development-subset"):
        measure(200, progress)
    monkeypatch.setattr(math_metrics, "evaluate_gsm8k", original)
    measure(100, progress)
    assert calls["full"] == ["step-0"]
    assert len(calls["loss"]) == 1
    assert (
        read_json(math_metrics.metric_path(root, "gsm8k-development-subset", 100))["accuracy"] == 50
    )
