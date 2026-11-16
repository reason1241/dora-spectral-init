"""Read and validate saved study manifests, test results, and runtime ledgers."""

import hashlib
import json
import math

import yaml

from dora_spectral.common.conditions import condition_settings
from dora_spectral.common.io import read_json
from dora_spectral.reporting.results import load_test_results
from dora_spectral.tasks.gsm8k_answers import parse_answer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def study_conditions(manifest):
    configured = condition_settings(manifest["config"])
    if manifest.get("conditions", configured) != configured:
        raise ValueError("study conditions differ from the saved configuration")
    return configured


def study_mode(manifest):
    """Read the saved protocol mode and check fixed studies have single resolved settings."""
    mode = manifest["config"].get("study_mode", "search")
    if mode not in ("search", "fixed"):
        raise ValueError("study_mode must be 'search' or 'fixed'")
    if mode == "fixed":
        for condition in study_conditions(manifest):
            controlled = condition not in ("L0", "D0")
            rates = manifest["learning_rates" if controlled else "baseline_learning_rates"]
            if len(rates) != 1 or (controlled and len(manifest["gammas"]) != 1):
                raise ValueError("fixed study_mode requires one LR and gamma per active condition")
    return mode


def read_study(directory):
    """Return a saved study after checking config copies, condition scope, and frozen identity."""
    manifest = read_json(directory / "study.json")
    study_conditions(manifest)
    study_mode(manifest)
    if read_json(directory / "config.json") != manifest["config"]:
        raise ValueError("study configuration changed")
    if yaml.safe_load((directory / "config.yaml").read_text()) != manifest["config"]:
        raise ValueError("study YAML configuration changed")
    frozen = directory / "frozen.json"
    if frozen.exists() and read_json(frozen)["study_sha256"] != sha(directory / "study.json"):
        raise ValueError("frozen study manifest changed")
    return manifest


def load_confirmed(directory, manifest):
    """Return paired test outcomes, seed rows, and selections from a complete saved study."""
    selected = read_json(directory / "selection.json")
    if selected["study_sha256"] != sha(directory / "study.json"):
        raise ValueError("selection is not bound to this study")
    plan = read_json(directory / "confirmation-plan.json")
    if plan["selection_sha256"] != sha(directory / "selection.json"):
        raise ValueError("selected settings changed after confirmation")
    cases = [("BASE", 0)] + [
        (condition, seed)
        for seed in manifest["confirmation_seeds"]
        for condition in study_conditions(manifest)
    ]
    for condition, seed in cases:
        root = directory / "test" / ("BASE" if condition == "BASE" else f"{condition}-s{seed}")
        if not (root / "run.json").exists() or not (root / "metrics.json").exists():
            raise ValueError("every locked test result must be complete before analysis")
        metadata, metrics = read_json(root / "run.json"), read_json(root / "metrics.json")
        if any(
            metadata.get(key) != manifest[key]
            for key in ("source_sha256", "data_sha256", "versions")
        ):
            raise ValueError(f"job provenance mismatch: {root}")
        if metadata["condition"] != condition or metadata["seed"] != seed:
            raise ValueError(f"job identity mismatch: {root}")
        expected_config = manifest["config"].copy()
        if condition != "BASE":
            winner = selected["winners"][condition]
            expected_config.update(
                learning_rate=winner["learning_rate"], gamma=winner["gamma"], counterfactuals=False
            )
            if manifest["config"].get("tracking"):
                expected_config["tracking_enabled"] = True
        if metadata["config"] != expected_config:
            raise ValueError(f"job shared configuration mismatch: {root}")
        if metrics["count"] != 1319:
            raise ValueError("every locked test result must be complete before analysis")
        if not all(math.isfinite(metrics[key]) for key in ("accuracy", "answer_nll", "seconds")):
            raise ValueError(f"nonfinite evaluation: {root}")
        predictions = read_json(root / "predictions.json")
        if [row["id"] for row in predictions] != list(range(1319)) or any(
            type(row["correct"]) is not bool for row in predictions
        ):
            raise ValueError(f"evaluation IDs/denominator differ: {root}")
        accuracy = 100 * sum(row["correct"] for row in predictions) / len(predictions)
        if abs(accuracy - metrics["accuracy"]) > 1e-9:
            raise ValueError(f"accuracy does not match saved predictions: {root}")
    return load_test_results(
        directory,
        manifest,
        selected,
        study_conditions(manifest),
        parse_answer=parse_answer,
        expected_ids=range(1319),
    )


def ledger(directory):
    path = directory / "ledger.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def runtime_by_stage(directory):
    """Sum recorded timers only; old manual charges are not measured runtime."""

    def checked(seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("recorded runtime must be finite and nonnegative")
        return seconds

    costs = {"validation": checked(read_json(directory / "validation-evidence.json")["seconds"])}
    for row in ledger(directory):
        if "directory" in row:
            costs[row["phase"]] = costs.get(row["phase"], 0) + checked(row["seconds"])
    return costs


def runtime_accounting(directory):
    return {
        "measured_runtime_hours": sum(runtime_by_stage(directory).values()) / 3600,
        "allocated_gpu_hours": None,
        "scope": (
            "Selected validation and recorded child-job wall time. Earlier runs, idle "
            "allocation, and unrecorded terminations are excluded; total allocation is unknown."
        ),
    }
