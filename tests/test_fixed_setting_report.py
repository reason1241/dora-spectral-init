import hashlib
import json

import pytest

from dora_spectral.common.io import read_json, write_json
from experiments import rank_sensitivity as experiment


def test_analyze_saved_results_without_training_cache_or_current_identity(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    monkeypatch.setattr("dora_spectral.workflows.execution.export_experiment", lambda path: path)
    root = tmp_path / "rank-4"
    config = {
        "rank": 4,
        "learning_rate": 1e-4,
        "gamma": 1,
        "tracking": {
            "loss": {"steps": [0, 1, 2, 3], "examples": 500},
            "accuracy": {"steps": []},
        },
    }
    settings = {
        "config": config,
        "conditions": ["A-S"],
        "confirmation_seeds": [101, 202, 303],
        "source_sha256": {"engine/training.py": "recorded-code"},
        "data_sha256": "recorded-data",
        "experiment_sha256": "recorded-script",
        "epoch_steps": 1,
        "horizon": 3,
        "development_ids": list(range(500)),
        "gamma": 1,
        "learning_rate": 1e-4,
    }
    write_json(root / "settings.json", settings)
    original = (root / "settings.json").read_bytes()
    identity = hashlib.sha256(original).hexdigest()
    predictions = [
        {
            "id": i,
            "question_sha256": f"q{i}",
            "reference_answer": "4",
            "text": "#### 4",
            "truncated": False,
            "correct": True,
        }
        for i in range(1319)
    ]
    for name in ["BASE", "A-S-s101", "A-S-s202", "A-S-s303"]:
        output = root / "test" / name
        write_json(output / "status.json", {"status": "complete"})
        write_json(output / "predictions.json", predictions)
        write_json(
            output / "metrics.json",
            {"count": 1319, "accuracy": 100, "answer_nll": 0.5, "seconds": 1},
        )
        if name == "BASE":
            continue
        seed = int(name.rsplit("s", 1)[1])
        write_json(
            output / "run.json",
            {
                "condition": "A-S",
                "seed": seed,
                "config": config,
                "source_sha256": settings["source_sha256"],
                "data_sha256": settings["data_sha256"],
                "settings_sha256": identity,
            },
        )
        training = root / "confirmation" / name
        write_json(training / "training-summary.json", {"seconds": 3, "peak_reserved_bytes": 0})
        (training / "training.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "step": step,
                        "elapsed_seconds": step,
                        "training_seconds": step,
                        "cumulative_examples": step * 32,
                        "cumulative_supervised_tokens": step * 64,
                    }
                )
                + "\n"
                for step in (1, 2, 3)
            )
        )
        for step in (0, 1, 2, 3):
            write_json(
                training / f"tracking/step-{step}/loss.json",
                {
                    "step": step,
                    "count": 500,
                    "example_ids": list(range(500)),
                    "answer_nll": 0.5,
                    "training_seconds": step,
                    "training_elapsed_seconds": step,
                    "cumulative_examples": step * 32,
                    "cumulative_supervised_tokens": step * 64,
                    "evaluation_seconds": 1,
                    "timing_definition": "training",
                },
            )
            if step:
                write_json(training / f"development-step-{step}/metrics.json", {"answer_nll": 0.5})
                write_json(
                    training / f"development-step-{step}/predictions.json",
                    predictions[: 500 if step == 3 else 128],
                )

    def unexpected(*args, **kwargs):
        pytest.fail("analysis must use saved settings and results")

    for name in ("prepare", "load_prepared", "initialize", "require_gpu"):
        monkeypatch.setattr(experiment, name, unexpected)
    assert (
        experiment.main(
            ["analyze", "--ranks", "4", "--directory", str(tmp_path), "--resamples", "100"]
        )
        == 0
    )
    assert (root / "settings.json").read_bytes() == original
    assert not (tmp_path / "data").exists()
    assert read_json(root / "analysis/statistics.json")["test_count"] == 1319
    assert (root / "analysis/seed-results.csv").exists()
    assert "accuracy" in (root / "analysis/learning-curves.csv").read_text()
    assert len(list((root / "analysis/figures").glob("*.png"))) == 4
