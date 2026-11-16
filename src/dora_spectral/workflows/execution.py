"""Run identity, GPU validation, allocation budgets, and interruption handling."""

import fcntl
import hashlib
import math
import signal
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from dora_spectral.common.provenance import execution_hashes, record_provenance
from dora_spectral.engine.training import Budget, write_json
from dora_spectral.reporting.export import export_experiment
from dora_spectral.reporting.results import read_json
from dora_spectral.workflows.records import run_metadata


@contextmanager
def budget_signals(budget):
    """Request a safe stop on SIGINT/SIGTERM, then restore the caller's handlers."""
    handlers = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
    try:
        for number in handlers:
            signal.signal(number, lambda signum, frame: setattr(budget, "cancelled", True))
        yield
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)


def initialize(directory, config, prepared, examples, *, seeds, epoch_counts, script):
    """Save resolved settings; require the same settings and implementation on resume."""
    metadata = run_metadata(config, "FIXED-RANK", 0, prepared, sources=execution_hashes())
    epoch = math.ceil(len(examples["train"]) / config["batch_size"])
    settings = {
        **metadata,
        "experiment_sha256": hashlib.sha256(Path(script).read_bytes()).hexdigest(),
        "lockfile_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
        "conditions": config["conditions"],
        "confirmation_seeds": list(seeds),
        "learning_rate": config["learning_rate"],
        "gamma": config["gamma"],
        "epoch_evaluation_counts": list(epoch_counts),
        "epoch_steps": epoch,
        "horizon": epoch * config["epochs"],
        "development_ids": [row["id"] for row in examples["development"]],
    }
    path = directory / "settings.json"
    if path.exists() and read_json(path) != settings:
        raise ValueError("experiment settings or code changed; use a new directory")
    write_json(path, settings)
    record_provenance(directory, script)
    return settings


def validate_rank(directory, data, config, budget, *, prepared_data=None, overfit_steps=100):
    """Reuse successful GPU validation or save a fresh validation attempt."""
    from dora_spectral.workflows.validation import validate

    evidence = directory / "validation.json"
    if not evidence.exists():
        budget = budget()
        attempt = 1
        while (directory / f"validation-{attempt}").exists():
            attempt += 1
        validation_dir = directory / f"validation-{attempt}"
        with budget_signals(budget):
            result = validate(
                SimpleNamespace(
                    data=data,
                    directory=validation_dir,
                    seconds=budget.seconds,
                    overfit_steps=overfit_steps,
                ),
                config,
                budget=budget,
                prepared_data=prepared_data,
            )
        if result:
            raise RuntimeError(f"GPU validation failed: {validation_dir}")
        write_json(evidence, read_json(validation_dir / "validation.json"))
    if not read_json(evidence)["passed"]:
        raise ValueError(f"GPU validation failed: {evidence}")


def require_validation(directory, config, settings):
    """Require successful numerical validation for the run's code, data, and settings."""
    evidence = read_json(directory / "validation.json")
    if (
        not evidence["passed"]
        or {
            key: value
            for key, value in evidence["source_sha256"].items()
            if key in settings["source_sha256"]
        }
        != settings["source_sha256"]
        or evidence["data_sha256"] != settings["data_sha256"]
        or any(evidence["config"][key] != value for key, value in config.items())
    ):
        raise ValueError("GPU validation does not match this experiment")


@contextmanager
def session(directory, wall_hours):
    """Own the output directory and provide per-run budgets from one allocation."""
    directory.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wall_hours * 3600

    def next_budget():
        budget = Budget(max(0, deadline - time.monotonic()))
        budget.check(reserve=120)
        return budget

    with (directory / "experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield next_budget
        finally:
            destination = export_experiment(directory)
            print(f"Experiment evidence: {destination}", flush=True)
