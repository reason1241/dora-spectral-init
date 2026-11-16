"""Candidate ranking and immutable learning-rate decisions."""

import hashlib
import math

from dora_spectral.common.io import read_json, write_json
from dora_spectral.reporting.results import finished


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, value):
    """Save a decision once; require identical content on subsequent calls."""
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"saved decision differs: {path}")
    else:
        write_json(path, value)
    return value


def ranked_candidates(records):
    """Rank finite candidate metrics by accuracy, NLL, then smaller learning rate."""
    if any(
        not all(math.isfinite(row[key]) for key in ("accuracy", "answer_nll", "learning_rate"))
        for row in records
    ):
        raise ValueError("candidate metrics must be finite")
    return sorted(
        records, key=lambda row: (-row["accuracy"], row["answer_nll"], row["learning_rate"])
    )


def completed_run(directory, step):
    summary = directory / "training-summary.json"
    return (
        finished(directory) and summary.exists() and read_json(summary)["completed_steps"] >= step
    )


def candidate_directory(directory, learning_rate):
    return directory / f"lr-{learning_rate:g}"


def read_selection(directory, condition, study_sha256):
    selected = read_json(directory / "selection.json")
    if selected["condition"] != condition or selected["study_sha256"] != study_sha256:
        raise ValueError("selected learning rate belongs to a different study/condition")
    return selected


def tune_condition(
    directory,
    *,
    condition,
    learning_rates,
    screen_step,
    horizon,
    study_sha256,
    run_candidate,
    result_path,
    promote_count=2,
):
    """Screen every LR, continue the top candidates, and freeze a per-condition choice.

    run_candidate(lr, target_step) must complete or raise on interruption; numerical
    failures are explicitly recorded in candidate directories by the caller.
    result_path(directory, step) identifies the completed selection metrics.
    """
    if (directory / "selection.json").exists():
        return read_selection(directory, condition, study_sha256)

    def failed(root):
        return (root / "numerical-failure.json").exists()

    def record(lr, step):
        return {
            "learning_rate": lr,
            **read_json(result_path(candidate_directory(directory, lr), step)),
        }

    for lr in learning_rates:
        root = candidate_directory(directory, lr)
        if not failed(root) and not result_path(root, screen_step).exists():
            run_candidate(lr, screen_step)
    promotions_path = directory / "promotions.json"
    if promotions_path.exists():
        promotions = read_json(promotions_path)
        if promotions["study_sha256"] != study_sha256:
            raise ValueError("promotion plan belongs to a different study")
    else:
        screened = ranked_candidates(
            [
                record(lr, screen_step)
                for lr in learning_rates
                if not failed(candidate_directory(directory, lr))
            ]
        )
        if not screened:
            raise ValueError("no numerically valid learning-rate candidates")
        promotions = freeze(
            promotions_path,
            {
                "study_sha256": study_sha256,
                "learning_rates": [row["learning_rate"] for row in screened[:promote_count]],
            },
        )
    for lr in promotions["learning_rates"]:
        root = candidate_directory(directory, lr)
        if not failed(root) and not completed_run(root, horizon):
            run_candidate(lr, horizon)
    finalists = ranked_candidates(
        [
            record(lr, horizon)
            for lr in promotions["learning_rates"]
            if not failed(candidate_directory(directory, lr))
        ]
    )
    if not finalists:
        raise ValueError("no promoted candidate completed without numerical failure")
    winner = finalists[0]
    return freeze(
        directory / "selection.json",
        {
            "study_sha256": study_sha256,
            "condition": condition,
            "learning_rate": winner["learning_rate"],
            "gamma": 1.0,
            "boundary": winner["learning_rate"] in (min(learning_rates), max(learning_rates)),
            "finalists": finalists,
            "numerical_failures": [
                lr for lr in learning_rates if failed(candidate_directory(directory, lr))
            ],
        },
    )
