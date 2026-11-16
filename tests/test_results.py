import hashlib
import subprocess
import sys

import numpy as np
import pytest

from dora_spectral.common.io import read_json, write_json
from dora_spectral.data.gsm8k_answers import parse_answer
from dora_spectral.reporting.results import load_test_results


def predictions(ids=range(4)):
    return [
        {
            "id": i,
            "question_sha256": f"q{i}",
            "reference_answer": "2",
            "text": "#### 2",
            "truncated": False,
            "correct": True,
        }
        for i in ids
    ]


@pytest.fixture
def results(tmp_path):
    manifest = {
        "conditions": ["A-R", "A-S"],
        "confirmation_seeds": [1, 2, 3],
        "data_sha256": "data",
        "config": {"rank": 2},
        "test_count": 4,
    }
    write_json(tmp_path / "settings.json", manifest)
    identity = hashlib.sha256((tmp_path / "settings.json").read_bytes()).hexdigest()
    selected = {name: {"learning_rate": 0.01, "gamma": 1} for name in manifest["conditions"]}
    for condition, seed in [("BASE", 0)] + [
        (c, s) for s in (1, 2, 3) for c in manifest["conditions"]
    ]:
        name = "BASE" if condition == "BASE" else f"{condition}-s{seed}"
        root = tmp_path / "test" / name
        write_json(root / "status.json", {"status": "complete"})
        write_json(
            root / "run.json",
            {
                "condition": condition,
                "seed": seed,
                "settings_sha256": identity,
                "data_sha256": "data",
                "config": {"rank": 2, "learning_rate": 0.01, "gamma": 1},
            },
        )
        write_json(root / "predictions.json", predictions())
        write_json(root / "metrics.json", {"count": 4, "accuracy": 100, "answer_nll": 0.5})
    return tmp_path, manifest, selected


def test_read_paired_results_without_training_cache(results):
    root, manifest, selected = results
    outcomes, table, base = load_test_results(root, manifest, selected, parse_answer=parse_answer)
    np.testing.assert_array_equal(outcomes, np.ones((3, 2, 4)))
    assert list(zip(table.seed, table.condition, strict=True)) == [
        (s, c) for s in (1, 2, 3) for c in ("A-R", "A-S")
    ]
    assert base["accuracy"] == 100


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
    root, manifest, selected = results
    path = root / "test/A-S-s1/predictions.json"
    rows = read_json(path)
    rows[0].update(change)
    write_json(path, rows)
    with pytest.raises(ValueError, match=match):
        load_test_results(root, manifest, selected, parse_answer=parse_answer)


@pytest.mark.parametrize(
    "file,change,match",
    [
        ("status.json", {"status": "interrupted"}, "must finish"),
        ("metrics.json", {"accuracy": 50}, "metrics disagree"),
        ("run.json", {"settings_sha256": "wrong"}, "identity differs"),
    ],
)
def test_reject_incomplete_or_misidentified_results(results, file, change, match):
    root, manifest, selected = results
    path = root / "test/A-S-s1" / file
    record = read_json(path)
    record.update(change)
    write_json(path, record)
    with pytest.raises(ValueError, match=match):
        load_test_results(root, manifest, selected, parse_answer=parse_answer)


def test_analysis_imports_without_training_libraries():
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch','transformers','peft','datasets'}:
            raise ImportError(fullname)
sys.meta_path.insert(0,Block())
from dora_spectral.reporting.report import analyze
from dora_spectral.reporting.statistics import summarize_contrasts
import numpy as np
result=summarize_contrasts(np.zeros((3,4,2)),
    conditions=['A-S','A-R','D-S','D-R'],resamples=100)
assert result['J']['mean_pp']==0
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("key,value", [("rank", 8), ("learning_rate", 0.5), ("gamma", 2)])
def test_test_configuration_matches_declared_condition(results, key, value):
    root, manifest, selected = results
    path = root / "test/A-S-s1/run.json"
    metadata = read_json(path)
    metadata["config"][key] = value
    write_json(path, metadata)
    with pytest.raises(ValueError, match="configuration differs"):
        load_test_results(root, manifest, selected, parse_answer=parse_answer)
