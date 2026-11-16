import csv

from dora_spectral.common.io import write_json
from dora_spectral.reporting.report import search_report


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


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
