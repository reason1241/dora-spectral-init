import hashlib
import json
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

from dora_spectral.reporting.results import load_test_results


@pytest.fixture
def results(tmp_path):
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    selected = {"winners": {name: {"learning_rate": 0.01, "gamma": 1} for name in ("A-S", "A-R")}}
    save(tmp_path / "selection.json", selected)
    selection_hash = hashlib.sha256((tmp_path / "selection.json").read_bytes()).hexdigest()
    manifest = {
        "confirmation_seeds": [1, 2, 3],
        "source_sha256": "source",
        "data_sha256": "data",
        "config": {"rank": 2},
    }
    predictions = [
        {
            "id": i,
            "question_sha256": f"q{i}",
            "reference_answer": "2",
            "text": "2",
            "truncated": False,
            "correct": True,
        }
        for i in range(2)
    ]
    save(tmp_path / "test/BASE/predictions.json", predictions)
    for seed in manifest["confirmation_seeds"]:
        for condition in selected["winners"]:
            root = tmp_path / f"test/{condition}-s{seed}"
            save(root / "predictions.json", predictions)
            save(
                root / "run.json",
                {
                    "source_sha256": "source",
                    "data_sha256": "data",
                    "selection_sha256": selection_hash,
                    "condition": condition,
                    "seed": seed,
                    "config": selected["winners"][condition],
                },
            )
            save(
                root / "metrics.json",
                {"count": 2, "accuracy": 100, "answer_nll": 0.5, "seconds": 1},
            )
            save(
                tmp_path / f"confirmation/{condition}-s{seed}/training-summary.json",
                {"seconds": 5, "peak_reserved_bytes": 2**30},
            )

    def load():
        return load_test_results(
            tmp_path,
            manifest,
            selected,
            ["A-R", "A-S"],
            parse_answer=Fraction,
            expected_ids=range(2),
        )

    return tmp_path, load


def test_read_paired_results_without_study_execution(results):
    _, load = results
    outcomes, table, selected = load()
    np.testing.assert_array_equal(outcomes, np.ones((3, 2, 2)))
    assert [(row["seed"], row["condition"]) for row in table] == [
        (seed, condition) for seed in (1, 2, 3) for condition in ("A-R", "A-S")
    ]
    assert all(row["peak_reserved_GiB"] == 1 for row in table)
    assert set(selected["winners"]) == {"A-S", "A-R"}


@pytest.mark.parametrize(
    "change,match",
    [
        ({"correct": False}, "strict scoring"),
        ({"truncated": True}, "strict scoring"),
        ({"question_sha256": "other"}, "pairing differs"),
        ({"reference_answer": "2.0"}, "pairing differs"),
        ({"id": 9}, "expected question"),
    ],
)
def test_reject_unpaired_or_incorrect_predictions(results, change, match):
    root, load = results
    path = root / "test/A-S-s1/predictions.json"
    rows = json.loads(path.read_text())
    rows[0].update(change)
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match=match):
        load()


def test_analysis_components_import_without_execution_dependencies():
    pytest.importorskip("scipy")
    script = """
import importlib.abc
import sys

class BlockExecutionImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ("torch", "transformers", "peft", "dora_spectral.engine",
                   "dora_spectral.workflows", "dora_spectral.tasks")
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise ImportError("unexpected execution dependency: " + fullname)

sys.meta_path.insert(0, BlockExecutionImports())
from dora_spectral.reporting.results import load_test_results
from dora_spectral.reporting.curves import learning_curve_rows
from dora_spectral.common.schedules import tracking_settings
assert tracking_settings({}, 6, 2, 10)["loss"] == {"steps": [], "examples": 10}
from dora_spectral.reporting.fixed_setting_report import analyze_fixed
from dora_spectral.reporting.statistics import summarize_contrasts
import numpy as np
assert summarize_contrasts(np.zeros((3, 4, 2)),
                          conditions=["A-S", "A-R", "D-S", "D-R"],
                          resamples=100)["J"]["mean_pp"] == 0
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_fixed_results_bind_to_explicit_settings_path(results):
    root, _ = results
    settings_path = root / "settings.json"
    settings_path.write_text('{"recipe": "fixed"}')
    identity = hashlib.sha256(settings_path.read_bytes()).hexdigest()
    selected = json.loads((root / "selection.json").read_text())
    (root / "selection.json").unlink()
    for path in root.glob("test/*/run.json"):
        record = json.loads(path.read_text())
        record.pop("selection_sha256")
        record["settings_sha256"] = identity
        path.write_text(json.dumps(record))
    outcomes, table, _ = load_test_results(
        root,
        {
            "confirmation_seeds": [1, 2, 3],
            "source_sha256": "source",
            "data_sha256": "data",
            "config": {"rank": 2},
        },
        selected,
        ["A-S", "A-R"],
        parse_answer=Fraction,
        expected_ids=range(2),
        identity_path=settings_path,
    )
    assert outcomes.shape == (3, 2, 2) and len(table) == 6
    settings_path.write_text('{"recipe": "changed"}')
    with pytest.raises(ValueError, match="provenance mismatch"):
        load_test_results(
            root,
            {
                "confirmation_seeds": [1],
                "source_sha256": "source",
                "data_sha256": "data",
                "config": {"rank": 2},
            },
            selected,
            ["A-S"],
            parse_answer=Fraction,
            expected_ids=range(2),
            identity_path=settings_path,
        )
