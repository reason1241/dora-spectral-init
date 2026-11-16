"""Read completed outcomes and verify scientific identity and question pairing."""

import hashlib
from fractions import Fraction

from dora_spectral.common.io import read_json


def finished(directory):
    path = directory / "status.json"
    return path.exists() and read_json(path)["status"] == "complete"


def validated_predictions(path, *, parse_answer, expected_ids):
    """Read ordered prediction rows and verify their saved strict correctness flags."""
    rows = read_json(path)
    if [row["id"] for row in rows] != list(expected_ids):
        raise ValueError(f"need every expected question in order: {path}")
    for row in rows:
        answer = parse_answer(row["text"])
        correct = (
            not row["truncated"]
            and answer is not None
            and answer == Fraction(row["reference_answer"])
        )
        if type(row["correct"]) is not bool or row["correct"] != correct:
            raise ValueError(f"saved correctness does not match strict scoring: {path}")
    return rows


def load_test_results(directory, manifest, selected, *, parse_answer):
    """Return paired [seed, condition, question] outcomes, seed table and base metrics."""
    import numpy as np
    import pandas as pd

    identity = hashlib.sha256((directory / "settings.json").read_bytes()).hexdigest()
    conditions, seeds = manifest["conditions"], manifest["confirmation_seeds"]
    expected_ids = list(range(manifest["test_count"]))
    signature = None
    records, outcomes = [], []
    jobs = [("BASE", 0)] + [(condition, seed) for seed in seeds for condition in conditions]
    for condition, seed in jobs:
        name = "BASE" if condition == "BASE" else f"{condition}-s{seed}"
        path = directory / "test" / name
        if not finished(path):
            raise ValueError(f"all planned test runs must finish before analysis: {name}")
        metadata, metrics = read_json(path / "run.json"), read_json(path / "metrics.json")
        if (
            metadata["settings_sha256"] != identity
            or metadata["data_sha256"] != manifest["data_sha256"]
            or metadata["condition"] != condition
            or metadata["seed"] != seed
        ):
            raise ValueError(f"test identity differs from the experiment: {path}")
        predictions = validated_predictions(
            path / "predictions.json", parse_answer=parse_answer, expected_ids=expected_ids
        )
        questions = pd.DataFrame(predictions)[["id", "question_sha256", "reference_answer"]]
        if signature is None:
            signature = questions
            base = metrics
        elif not signature.equals(questions):
            raise ValueError("question/reference pairing differs across conditions")
        values = np.asarray([row["correct"] for row in predictions], dtype=float)
        if metrics["count"] != len(values) or not np.isclose(
            metrics["accuracy"], values.mean() * 100, rtol=0, atol=1e-9
        ):
            raise ValueError(f"metrics disagree with test predictions: {path}")
        if condition == "BASE":
            continue
        winner = selected[condition]
        if metadata["config"]["rank"] != manifest["config"]["rank"] or any(
            metadata["config"][key] != winner[key] for key in ("learning_rate", "gamma")
        ):
            raise ValueError(f"test configuration differs from selected settings: {path}")
        selection = directory / "tuning" / condition / "selection.json"
        if (
            selection.exists()
            and metadata["selected_lr_sha256"] != hashlib.sha256(selection.read_bytes()).hexdigest()
        ):
            raise ValueError(f"test result uses a different selected learning rate: {path}")
        records.append(
            {
                "condition": condition,
                "seed": seed,
                "rank": manifest["config"]["rank"],
                "learning_rate": winner["learning_rate"],
                "gamma": winner["gamma"],
                "accuracy": metrics["accuracy"],
                "answer_nll": metrics["answer_nll"],
                "count": metrics["count"],
            }
        )
        outcomes.extend(
            {"seed": seed, "condition": condition, "id": row["id"], "correct": row["correct"]}
            for row in predictions
        )
    paired = pd.DataFrame(outcomes).pivot(
        index=["seed", "id"], columns="condition", values="correct"
    )
    paired = paired.reindex(
        index=pd.MultiIndex.from_product([seeds, expected_ids]), columns=conditions
    )
    correct = paired.to_numpy(dtype=float).reshape(len(seeds), len(expected_ids), len(conditions))
    return correct.transpose(0, 2, 1), pd.DataFrame(records), base
