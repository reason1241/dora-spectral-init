import copy
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

from dora_spectral.common.io import read_json, write_json
from dora_spectral.reporting.historical import (
    load_confirmed,
    read_study,
    runtime_accounting,
    runtime_by_stage,
    sha,
    study_mode,
)


@pytest.fixture
def saved_study(tmp_path):
    root = tmp_path / "saved"
    conditions = ["A-S", "A-R", "D-S", "D-R"]
    seeds = [101, 202, 303]
    config = {
        "rank": 8,
        "conditions": conditions,
        "study_mode": "fixed",
        "search": {"learning_rates": [1e-4], "gammas": [1], "baseline_learning_rates": [1e-4]},
        "tracking": {"loss": {"steps": [0, 1, 2, 3], "examples": 2}},
    }
    manifest = {
        "config": config,
        "conditions": conditions,
        "confirmation_seeds": seeds,
        "source_sha256": {"old-training.py": "recorded-source"},
        "data_sha256": "recorded-data",
        "versions": {"torch": "recorded-version"},
        "learning_rates": [1e-4],
        "gammas": [1],
        "baseline_learning_rates": [1e-4],
        "epoch_steps": 1,
        "horizon": 3,
        "development_ids": [0, 1],
        "practical_margin_pp": 2,
        "target_hours": 100,
    }
    write_json(root / "study.json", manifest)
    write_json(root / "config.json", config)
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    write_json(root / "frozen.json", {"study_sha256": sha(root / "study.json")})
    selected = {
        "study_sha256": sha(root / "study.json"),
        "scope": "fixed paired study",
        "boundaries": [],
        "full_run_finalists": [],
        "winners": {condition: {"learning_rate": 1e-4, "gamma": 1} for condition in conditions},
    }
    write_json(root / "selection.json", selected)
    write_json(root / "confirmation-plan.json", {"selection_sha256": sha(root / "selection.json")})
    write_json(root / "validation-evidence.json", {"seconds": 5})
    (root / "ledger.jsonl").write_text(
        json.dumps({"directory": "confirmation/A-S-s101", "phase": "confirm", "seconds": 12})
        + "\n"
        + json.dumps({"phase": "earlier-allocation", "seconds": 99999})
        + "\n"
    )
    cases = [("BASE", 0)] + [(condition, seed) for seed in seeds for condition in conditions]
    for condition, seed in cases:
        name = "BASE" if condition == "BASE" else f"{condition}-s{seed}"
        index = conditions.index(condition) if condition != "BASE" else 0
        rows = [
            {
                "id": i,
                "question_sha256": f"q{i}",
                "reference_answer": "4",
                "text": "#### 4" if i % (index + 2) else "#### 0",
                "truncated": False,
                "correct": bool(i % (index + 2)),
            }
            for i in range(1319)
        ]
        expected = (
            config
            if condition == "BASE"
            else dict(
                config, learning_rate=1e-4, gamma=1, counterfactuals=False, tracking_enabled=True
            )
        )
        metadata = {
            "condition": condition,
            "seed": seed,
            "config": expected,
            "source_sha256": manifest["source_sha256"],
            "data_sha256": manifest["data_sha256"],
            "versions": manifest["versions"],
            "selection_sha256": sha(root / "selection.json"),
        }
        destination = root / "test" / name
        write_json(destination / "run.json", metadata)
        write_json(
            destination / "metrics.json",
            {
                "count": len(rows),
                "accuracy": 100 * sum(r["correct"] for r in rows) / len(rows),
                "answer_nll": 0.5,
                "seconds": 1,
            },
        )
        write_json(destination / "predictions.json", rows)
        if condition == "BASE":
            continue
        training = root / "confirmation" / name
        write_json(training / "run.json", metadata)
        write_json(training / "training-summary.json", {"seconds": 3, "peak_reserved_bytes": 1024})
        (training / "training.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "step": step,
                        "elapsed_seconds": step,
                        "training_seconds": step,
                        "cumulative_supervised_tokens": step * 2,
                        "cumulative_examples": step,
                    }
                )
                + "\n"
                for step in [1, 2, 3]
            )
        )
        (training / "diagnostics.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "step": step,
                        "layers": [{"layer": "q_proj", "relative_net_movement": step * 0.1}],
                    }
                )
                + "\n"
                for step in [0, 1, 3]
            )
        )
        for step in [0, 1, 2, 3]:
            write_json(
                training / f"tracking/step-{step}/loss.json",
                {
                    "step": step,
                    "count": 2,
                    "example_ids": [0, 1],
                    "answer_nll": 1 / (step + 1),
                    "training_seconds": step,
                    "training_elapsed_seconds": step,
                    "cumulative_supervised_tokens": step * 2,
                    "cumulative_examples": step,
                    "evaluation_seconds": 0.1,
                    "timing_definition": "training",
                },
            )
            if step:
                write_json(training / f"development-step-{step}/metrics.json", {"answer_nll": 0.5})
                write_json(training / f"development-step-{step}/predictions.json", rows[:2])
    return root


def test_reads_complete_paired_results_without_checkpoints_or_current_versions(saved_study):
    manifest = read_study(saved_study)
    outcomes, table, selected = load_confirmed(saved_study, manifest)
    assert outcomes.shape == (3, 4, 1319)
    assert len(table) == 12
    assert [row["seed"] for row in table] == [101] * 4 + [202] * 4 + [303] * 4
    assert selected["study_sha256"] == sha(saved_study / "study.json")
    assert not list(saved_study.rglob("*.pt"))
    assert runtime_by_stage(saved_study) == {"validation": 5, "confirm": 12}
    assert runtime_accounting(saved_study)["measured_runtime_hours"] == 17 / 3600
    assert runtime_accounting(saved_study)["allocated_gpu_hours"] is None
    assert np.all(outcomes[0] == outcomes[1])


@pytest.mark.parametrize(
    "file,key,value,match",
    [
        ("test/BASE/run.json", "versions", {}, "provenance"),
        ("test/A-S-s101/run.json", "data_sha256", "other", "provenance"),
        ("test/A-S-s101/run.json", "seed", 999, "identity"),
        ("test/A-S-s101/run.json", "config", {}, "shared configuration"),
        ("test/A-S-s101/run.json", "selection_sha256", "other", "test provenance"),
        ("test/BASE/metrics.json", "accuracy", 0, "accuracy does not match"),
        ("test/A-S-s101/metrics.json", "count", 1318, "every locked test"),
        ("test/A-S-s101/metrics.json", "answer_nll", float("nan"), "nonfinite"),
        ("selection.json", "study_sha256", "other", "not bound"),
        ("confirmation-plan.json", "selection_sha256", "other", "changed after confirmation"),
    ],
)
def test_rejects_conflicting_or_incomplete_results(saved_study, file, key, value, match):
    manifest = read_study(saved_study)
    path = saved_study / file
    record = read_json(path)
    record[key] = value
    write_json(path, record)
    with pytest.raises(ValueError, match=match):
        load_confirmed(saved_study, manifest)


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("id", 99, "IDs/denominator"),
        ("correct", 0, "IDs/denominator"),
        ("text", "#### 4", "strict scoring"),
        ("question_sha256", "other", "pairing differs"),
    ],
)
def test_rejects_prediction_corruption(saved_study, key, value, match):
    manifest = read_study(saved_study)
    path = saved_study / "test/A-S-s101/predictions.json"
    rows = read_json(path)
    rows[0][key] = value
    write_json(path, rows)
    with pytest.raises(ValueError, match=match):
        load_confirmed(saved_study, manifest)


@pytest.mark.parametrize(
    "file,match",
    [
        ("config.json", "configuration changed"),
        ("config.yaml", "YAML configuration"),
        ("frozen.json", "frozen study"),
    ],
)
def test_checks_saved_manifest_copies(saved_study, file, match):
    (saved_study / file).write_text(
        '{"study_sha256": "changed"}' if file == "frozen.json" else "{}"
    )
    with pytest.raises(ValueError, match=match):
        read_study(saved_study)


def test_reads_saved_modes_and_condition_scope(saved_study):
    manifest = read_study(saved_study)
    assert study_mode(manifest) == "fixed"
    broken = copy.deepcopy(manifest)
    broken["conditions"] = ["A-S"]
    with pytest.raises(ValueError, match="conditions differ"):
        load_confirmed(saved_study, broken)
    broken = copy.deepcopy(manifest)
    broken["learning_rates"] = [1e-4, 2e-4]
    with pytest.raises(ValueError, match="one LR"):
        study_mode(broken)
    broken["config"].pop("study_mode")
    assert study_mode(broken) == "search"


def test_standalone_cli_runs_with_training_imports_blocked_and_preserves_input(
    saved_study, tmp_path
):
    output = tmp_path / "analysis"
    before = {
        p.relative_to(saved_study): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in saved_study.rglob("*")
        if p.is_file()
    }
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        names = ('torch', 'transformers', 'peft', 'datasets', 'dora_spectral.engine',
                 'dora_spectral.workflows', 'dora_spectral.models', 'dora_spectral.evaluation',
                 'dora_spectral.tasks.gsm8k')
        if any(fullname == name or fullname.startswith(name + '.') for name in names):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from dora_spectral.reporting.analysis import main
raise SystemExit(main(sys.argv[1:]))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "--directory",
            str(saved_study),
            "--output",
            str(output),
            "--resamples",
            "100",
            "--two-way",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "matplotlib")},
    )
    assert result.returncode == 0, result.stderr
    summary = read_json(output / "statistics.json")
    assert summary["conditions"] == ["A-S", "A-R", "D-S", "D-R"]
    assert summary["runtime_accounting"]["measured_runtime_hours"] == 17 / 3600
    assert (output / "figures/primary-interaction.png").exists()
    assert (output / "figures/effective-movement-time.png").exists()
    assert len(list((output / "figures").glob("*.png"))) == 6
    after = {
        p.relative_to(saved_study): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in saved_study.rglob("*")
        if p.is_file()
    }
    assert before == after


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf")])
def test_rejects_invalid_recorded_runtime(saved_study, seconds):
    (saved_study / "ledger.jsonl").write_text(
        json.dumps(
            {
                "directory": "confirmation/A-S-s101",
                "phase": "confirm",
                "seconds": seconds,
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="finite and nonnegative"):
        runtime_accounting(saved_study)


def test_requires_all_locked_test_results(saved_study):
    (saved_study / "test/A-R-s303/metrics.json").unlink()
    with pytest.raises(ValueError, match="every locked test"):
        load_confirmed(saved_study, read_study(saved_study))
