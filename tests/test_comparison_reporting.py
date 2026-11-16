import csv
import json

import numpy as np

from dora_spectral.common.io import write_json
from dora_spectral.reporting.comparisons import comparison_report
from dora_spectral.reporting.statistics import summarize_contrasts
from dora_spectral.reporting.tuned_math import search_report


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def test_reports_preserve_pairing_costs_and_common_diagnostic_layers(tmp_path):
    conditions = ["A-S", "A-R", "D-S", "D-R", "E-S", "E-R", "L0", "D0"]
    correct = np.random.default_rng(10).integers(0, 2, size=(3, 8, 5))
    contrasts = summarize_contrasts(correct, conditions=conditions, resamples=100, two_way=True)
    table = []
    for index, condition in enumerate(conditions):
        for seed_index, seed in enumerate([101, 202, 303]):
            table.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "learning_rate": 1e-4,
                    "gamma": 1,
                    "accuracy": correct[seed_index, index].mean() * 100,
                    "answer_nll": 1,
                    "training_seconds": 2,
                    "peak_reserved_GiB": 3,
                }
            )
            root = tmp_path / "confirmation" / f"{condition}-s{seed}"
            write_json(root / "run.json", {"condition": condition, "seed": seed})
            (root / "invocations.jsonl").write_text(
                json.dumps({"status": "interrupted", "seconds": 5})
                + "\n"
                + json.dumps({"status": "complete", "seconds": 7})
                + "\n"
            )
            write_json(root / "training-summary.json", {"seconds": 999})
            write_json(root / "training-timing.json", {"training": 2, "checkpoint_io": 0.5})
            (root / "training.jsonl").write_text(
                json.dumps({"step": 1, "training_seconds": 1})
                + "\n"
                + json.dumps({"step": 2, "training_seconds": 2})
                + "\n"
            )
            records = []
            for step in [0, 1, 2]:
                layer = {
                    "layer": "q_proj",
                    "relative_net_movement": step / 10,
                    "mean_row_angle_radians": step / 20,
                }
                if step:
                    layer.update(
                        step_norm=0.1, parallel_step_norm=0.03, perpendicular_step_norm=0.07
                    )
                if condition.startswith(("D", "E")):
                    layer.update(relative_magnitude_change=step / 10, magnitude_step_norm=0.01)
                layers = [layer]
                if step == 2:
                    layers.append(dict(layer, layer="extra_final_layer", relative_net_movement=999))
                records.append({"step": step, "layers": layers})
            # A repeated state from a retry should be represented once, by its last record.
            records.insert(2, {"step": 2, "layers": [dict(layer, relative_net_movement=888)]})
            (root / "diagnostics.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in records)
            )
    write_json(tmp_path / "test/BASE/metrics.json", {"accuracy": 20, "seconds": 1})
    output = tmp_path / "analysis"
    comparison_report(tmp_path, output, conditions, table, contrasts, 2)
    summaries = read_csv(output / "condition-results.csv")
    assert float(summaries[0]["accuracy_mean"]) == np.mean(correct[:, 0]) * 100
    assert summaries[0]["interrupted_invocations"] == "3"
    exported = {row["contrast"]: row for row in read_csv(output / "contrasts.csv")}
    assert float(exported["J"]["mean_pp"]) == contrasts["J"]["mean_pp"]
    assert float(exported["J"]["lower_95_pp"]) == contrasts["J"]["paired_seed_t_95_pp"][0]
    assert read_csv(output / "cost-by-stage.csv") == [
        {"stage": "confirmation", "recorded_invocation_hours": str(288 / 3600)}
    ]
    components = {
        row["component"]: float(row["seconds"]) for row in read_csv(output / "cost-components.csv")
    }
    assert components["training-loop/training"] == 48  # cumulative timings counted once
    diagnostic = read_csv(output / "diagnostic-summary.csv")
    assert len(diagnostic) == 72
    assert all(row["layer_count"] == "1" for row in diagnostic)
    assert all(
        float(row["relative_net_movement"]) == 0.2 for row in diagnostic if row["step"] == "2"
    )
    assert len(read_csv(output / "effective-weight-diagnostics.csv")) == 96
    assert len(list((output / "figures").glob("*.png"))) == 7


def test_lr_search_preserves_failures_without_inventing_zero_accuracy(tmp_path):
    root = tmp_path / "tuning/A-S"
    write_json(root / "promotions.json", {"learning_rates": [1e-4]})
    write_json(
        root / "lr-0.0001/measurements/gsm8k-development/step-10/metrics.json",
        {"accuracy": 25, "answer_nll": 2},
    )
    write_json(
        root / "lr-0.0001/measurements/gsm8k-development/step-30/metrics.json",
        {"accuracy": 30, "answer_nll": 1},
    )
    write_json(root / "lr-0.001/numerical-failure.json", {"reason": "nonfinite loss"})
    output = tmp_path / "analysis"
    (output / "figures").mkdir(parents=True)
    search_report(
        tmp_path,
        output,
        {"conditions": ["A-S"], "epoch_steps": 10, "horizon": 30, "learning_rates": [1e-4, 1e-3]},
        {
            "A-S": {
                "learning_rate": 1e-4,
                "boundary": True,
                "numerical_failures": [1e-3],
                "finalists": [{"learning_rate": 1e-4, "accuracy": 30}],
            }
        },
    )
    rows = read_csv(output / "lr-search.csv")
    failed = next(row for row in rows if row["status"] == "numerical_failure")
    assert failed["accuracy"] == "" and failed["failure"] == "nonfinite loss"
    assert len(rows) == 3
    assert (output / "figures/lr-search.png").exists()
