"""Read saved predictions and validate scoring, pairing, and provenance."""

import hashlib
import json
from fractions import Fraction

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def validated_predictions(path, *, parse_answer, expected_ids):
    """Load predictions and check their order and saved correctness.

    Inputs: path to a JSON list, parse_answer(text) returning a number or None,
    and expected_ids in question order. Each record requires id, reference_answer
    (numeric string), text, truncated (bool), and correct (bool).
    Returns: the original records; raises ValueError for order or scoring mismatches.

    Example JSON: [{"id": 0, "reference_answer": "4", "text": "#### 4",
                    "truncated": false, "correct": true}]
    With expected_ids=[0] and a parser extracting 4, returns that list.
    """
    rows = read_json(path)
    if [row["id"] for row in rows] != list(expected_ids):
        raise ValueError(f"need every expected question in order: {path}")
    for row in rows:
        reference = Fraction(row["reference_answer"])
        parsed = parse_answer(row["text"])
        expected = not row["truncated"] and parsed is not None and parsed == reference
        if type(row["correct"]) is not bool or row["correct"] != expected:
            raise ValueError(
                f"saved correctness does not match strict scoring: {path}, id {row['id']}"
            )
    return rows


def load_test_results(
    directory, manifest, selected, conditions, *, parse_answer, expected_ids, identity_path=None
):
    """Load study results into paired outcome arrays and per-seed records."""
    expected_ids = list(expected_ids)
    identity_key = "selection_sha256" if identity_path is None else "settings_sha256"
    identity_path = directory / "selection.json" if identity_path is None else identity_path
    identity_sha256 = hashlib.sha256(identity_path.read_bytes()).hexdigest()

    def predictions_at(path):
        return validated_predictions(path, parse_answer=parse_answer, expected_ids=expected_ids)

    baseline = predictions_at(directory / "test/BASE/predictions.json")
    signature = [(row["id"], row["question_sha256"], row["reference_answer"]) for row in baseline]
    correct = []
    table = []
    for seed in manifest["confirmation_seeds"]:
        block = []
        for condition in conditions:
            path = directory / f"test/{condition}-s{seed}"
            metadata, metrics = read_json(path / "run.json"), read_json(path / "metrics.json")
            if (
                metadata["source_sha256"] != manifest["source_sha256"]
                or metadata["data_sha256"] != manifest["data_sha256"]
                or metadata[identity_key] != identity_sha256
            ):
                raise ValueError(f"test provenance mismatch: {path}")
            winner = selected["winners"][condition]
            if (
                metadata["condition"] != condition
                or metadata["seed"] != seed
                or any(metadata["config"][key] != winner[key] for key in ("learning_rate", "gamma"))
            ):
                raise ValueError(f"test configuration differs from locked winner: {path}")
            predictions = predictions_at(path / "predictions.json")
            if [
                (row["id"], row["question_sha256"], row["reference_answer"]) for row in predictions
            ] != signature:
                raise ValueError("question/reference pairing differs across conditions")
            outcomes = np.array([row["correct"] for row in predictions], dtype=float)
            if (
                metrics["count"] != len(expected_ids)
                or abs(outcomes.mean() * 100 - metrics["accuracy"]) > 1e-9
            ):
                raise ValueError(f"metrics disagree with test predictions: {path}")
            block.append(outcomes)
            training = read_json(
                directory / f"confirmation/{condition}-s{seed}/training-summary.json"
            )
            table.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "rank": manifest["config"]["rank"],
                    "learning_rate": winner["learning_rate"],
                    "gamma": winner["gamma"],
                    "accuracy": metrics["accuracy"],
                    "answer_nll": metrics["answer_nll"],
                    "training_seconds": training["seconds"],
                    "test_generation_seconds": metrics["seconds"],
                    "peak_reserved_GiB": training["peak_reserved_bytes"] / 2**30,
                }
            )
        correct.append(block)
    return np.asarray(correct), table, selected


def finished(directory):
    """Return whether the run's last attempt completed successfully."""
    path = directory / "status.json"
    return path.exists() and read_json(path)["status"] == "complete"
