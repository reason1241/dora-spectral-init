import pytest
from test_results import predictions

from dora_spectral.common.io import read_json, write_json
from dora_spectral.data.gsm8k_answers import parse_answer
from dora_spectral.reporting.curves import measurement_rows, plot_learning_curves


def save_measurements(root, schedule):
    write_json(root / "run.json", {"measurement_plan": schedule})
    for name, descriptor in schedule.items():
        for step in descriptor["steps"]:
            count = descriptor.get("counts", {}).get(str(step), len(descriptor["example_ids"]))
            ids = descriptor["example_ids"][:count]
            path = root / "measurements" / name / f"step-{step}"
            write_json(
                path / "metrics.json",
                {
                    "step": step,
                    "example_ids": ids,
                    "count": count,
                    "dataset": descriptor["dataset"],
                    "split": "development",
                    "answer_nll": 0.5 / (step + 1),
                    "accuracy": 100,
                    "loss_unit": "nats_per_answer_token",
                    "supervised_tokens": count * 2,
                    "cumulative_input_tokens": step * 64,
                },
            )
            if "accuracy" in descriptor["metrics"]:
                write_json(path / "predictions.json", predictions(ids))


@pytest.fixture
def curves(tmp_path):
    schedule = {
        "loss": {
            "steps": [0, 1, 2],
            "example_ids": [0, 1],
            "metrics": ["answer_nll"],
            "dataset": "gsm8k",
        },
        "accuracy": {
            "steps": [1, 2],
            "example_ids": [0, 1, 2, 3],
            "counts": {"1": 2, "2": 4},
            "metrics": ["accuracy"],
            "dataset": "gsm8k",
        },
        "subset": {
            "steps": [1, 2],
            "example_ids": [0, 1],
            "metrics": ["accuracy"],
            "dataset": "gsm8k",
            "reuse_from": "accuracy",
        },
    }
    plan = {
        "conditions": ["A-S"],
        "confirmation_seeds": [1, 2, 3],
        "measurement_plans": {"confirmation": schedule},
    }
    selected = {"A-S": {"learning_rate": 0.001, "gamma": 1}}
    for seed in plan["confirmation_seeds"]:
        save_measurements(tmp_path / f"confirmation/A-S-s{seed}", schedule)
    return tmp_path, plan, selected


def test_planned_fixed_and_changing_subsets(curves):
    root, plan, selected = curves
    frame = measurement_rows(root, plan, selected, parse_answer=parse_answer)
    assert len(frame) == 21
    assert frame[frame.measurement == "accuracy"].example_ids_json.nunique() == 2
    assert frame[frame.measurement == "subset"].example_ids_json.nunique() == 1
    plot_learning_curves(frame, root)
    assert {p.name for p in root.glob("*.png")} == {
        "development-step.png",
        "development-cumulative_input_tokens.png",
    }


@pytest.mark.parametrize(
    "change,match",
    [
        ({"example_ids": [1, 0]}, "subset differs"),
        ({"loss_unit": "per_example"}, "loss unit differs"),
        ({"answer_nll": float("nan")}, "nonfinite"),
    ],
)
def test_reject_invalid_measurements(curves, change, match):
    root, plan, selected = curves
    path = root / "confirmation/A-S-s1/measurements/loss/step-0/metrics.json"
    record = read_json(path)
    record.update(change)
    write_json(path, record)
    with pytest.raises(ValueError, match=match):
        measurement_rows(root, plan, selected, parse_answer=parse_answer)


def test_required_measurement_missing(curves):
    root, plan, selected = curves
    (root / "confirmation/A-S-s1/measurements/subset/step-2/metrics.json").unlink()
    with pytest.raises(ValueError, match="missing scheduled"):
        measurement_rows(root, plan, selected, parse_answer=parse_answer)
