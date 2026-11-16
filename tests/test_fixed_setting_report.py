import hashlib

from test_curves import save_measurements
from test_results import predictions

from dora_spectral.common.io import read_json, write_json
from dora_spectral.reporting.report import analyze


def test_saved_evidence_produces_focused_complete_report(tmp_path):
    schedule = {
        "gsm8k-development": {
            "steps": [0, 1],
            "example_ids": [0, 1],
            "metrics": ["answer_nll", "accuracy"],
            "dataset": "gsm8k",
        }
    }
    plan = {
        "conditions": ["A-S", "A-R", "D-S", "D-R", "E-S", "E-R", "L0", "D0"],
        "confirmation_seeds": [1, 2, 3],
        "measurement_plans": {"confirmation": schedule},
        "test_count": 4,
        "data_sha256": "data",
        "config": {"rank": 4},
        "gamma": 1,
        "learning_rate": 0.001,
    }
    write_json(tmp_path / "settings.json", plan)
    identity = hashlib.sha256((tmp_path / "settings.json").read_bytes()).hexdigest()
    jobs = [("BASE", 0)] + [(c, s) for c in plan["conditions"] for s in plan["confirmation_seeds"]]
    for condition, seed in jobs:
        name = "BASE" if condition == "BASE" else f"{condition}-s{seed}"
        root = tmp_path / "test" / name
        write_json(root / "status.json", {"status": "complete"})
        write_json(
            root / "run.json",
            {
                "condition": condition,
                "seed": seed,
                "data_sha256": "data",
                "settings_sha256": identity,
                "config": {"rank": 4, "gamma": 1, "learning_rate": 0.001},
            },
        )
        write_json(root / "predictions.json", predictions())
        write_json(root / "metrics.json", {"count": 4, "accuracy": 100, "answer_nll": 0.5})
        if condition != "BASE":
            save_measurements(tmp_path / "confirmation" / name, schedule)
    analyze(tmp_path, plan, resamples=100)
    analysis = tmp_path / "analysis"
    assert {p.name for p in analysis.glob("*.csv")} == {
        "seed-results.csv",
        "condition-results.csv",
        "contrasts.csv",
        "measurements.csv",
    }
    assert len(list((analysis / "figures").glob("*.png"))) == 4
    contrasts = read_json(analysis / "statistics.json")["contrasts"]
    assert set(contrasts) == {
        "delta_A",
        "delta_D",
        "delta_E",
        "J",
        "I",
        "attached_minus_detached_S",
        "attached_minus_detached_R",
        "exact_vs_additive",
    }
    assert all(row["mean_pp"] == 0 for row in contrasts.values())
    (tmp_path / "confirmation/A-S-s1/measurements/gsm8k-development/step-0/metrics.json").unlink()
    import pytest

    with pytest.raises(ValueError, match="missing scheduled"):
        analyze(tmp_path, plan, resamples=100)
