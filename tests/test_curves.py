import json

import pytest

from dora_spectral.engine.training import write_json
from dora_spectral.reporting.curves import learning_curve_rows, plot_learning_curves


def test_scheduled_curves_and_missing_measurements(tmp_path):
    manifest = {
        "conditions": ["A-S"],
        "confirmation_seeds": [101, 202],
        "epoch_steps": 1,
        "horizon": 3,
        "development_ids": [0, 1],
        "config": {
            "rank": 8,
            "tracking": {
                name: {"steps": [0, "final"], "examples": 2} for name in ("loss", "accuracy")
            },
        },
    }
    selected = {"winners": {"A-S": {"gamma": 1, "learning_rate": 0.001}}}
    for seed in manifest["confirmation_seeds"]:
        root = tmp_path / f"confirmation/A-S-s{seed}"
        root.mkdir(parents=True)
        (root / "training.jsonl").write_text("")
        for step in (0, 3):
            for name, metric in (("loss", "answer_nll"), ("accuracy", "accuracy")):
                record = {
                    "step": step,
                    "count": 2,
                    "example_ids": [0, 1],
                    metric: 0.5 if name == "loss" else 50,
                    "training_seconds": step,
                    "training_elapsed_seconds": step + 0.1,
                    "cumulative_examples": step * 2,
                    "cumulative_supervised_tokens": step * 4,
                    "evaluation_seconds": 1,
                    "timing_definition": "training",
                }
                write_json(root / f"tracking/step-{step}/{name}.json", record)
    rows = learning_curve_rows(tmp_path, manifest, selected)
    assert len(rows) == 8
    assert {r["step"] for r in rows} == {0, 3}
    assert all(r["rank"] == 8 and r["count"] == 2 for r in rows)
    plot_learning_curves(rows, tmp_path, "fixed gamma=1")
    assert len(list(tmp_path.glob("learning-curves-*.png"))) == 3
    (tmp_path / "confirmation/A-S-s101/tracking/step-0/loss.json").unlink()
    with pytest.raises(ValueError, match="missing scheduled measurement"):
        learning_curve_rows(tmp_path, manifest, selected)


def test_historical_curves_do_not_invent_tokens_or_early_measurements(tmp_path):
    manifest = {
        "conditions": ["A-S"],
        "confirmation_seeds": [101],
        "development_ids": [0, 1],
        "config": {"rank": 16},
    }
    selected = {"winners": {"A-S": {"gamma": 0.3, "learning_rate": 0.001}}}
    root = tmp_path / "confirmation/A-S-s101"
    write_json(root / "development-step-203/metrics.json", {"answer_nll": 0.5})
    write_json(
        root / "development-step-203/predictions.json",
        [{"id": i, "correct": True, "truncated": False} for i in range(2)],
    )
    (root / "training.jsonl").write_text(json.dumps({"step": 203, "elapsed_seconds": 12}) + "\n")
    rows = learning_curve_rows(tmp_path, manifest, selected)
    assert {r["step"] for r in rows} == {203}
    assert all(r["cumulative_supervised_tokens"] is None for r in rows)
    assert all("legacy" in r["timing_definition"] for r in rows)
