"""Explicit inputs and execution for one training or evaluation run."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from dora_spectral.engine.training import Budget, train, write_json
from dora_spectral.workflows.execution import budget_signals
from dora_spectral.workflows.records import record_invocation, write_metadata


@dataclass(frozen=True)
class RunSpec:
    """Adapter condition and hyperparameters for one seeded run."""

    rank: int
    seed: int
    condition: str
    learning_rate: float
    gamma: float

    @property
    def name(self):
        return f"{self.condition}-s{self.seed}"


@dataclass(frozen=True)
class RunSettings:
    """Pinned model/data identities and training settings."""

    model: str
    model_revision: str
    epochs: int = 3
    max_length: int = 1024
    max_new_tokens: int = 512
    batch_size: int = 32
    microbatch_size: int = 4
    evaluation_batch_size: int = 4
    validation_examples: int = 500
    warmup_fraction: float = 0.03
    gradient_checkpointing: bool = False
    attention_backend: str = "sdpa"
    diagnostics: bool = True
    diagnostic_steps: tuple = (0, 1, 10, 50, 100, "epochs", "final")

    def config(self, spec):
        """Return the trainer's configuration for one run specification."""
        config = asdict(self)
        config["diagnostic_steps"] = list(self.diagnostic_steps)
        return dict(config, rank=spec.rank, learning_rate=spec.learning_rate, gamma=spec.gamma)


@dataclass(frozen=True)
class Measurements:
    """Development loss steps and generated-answer counts at each epoch."""

    loss_steps: tuple = (0, 10, 25, 50, 100, "epochs", "final")
    loss_examples: int = 500
    epoch_counts: tuple = (128, 128, 500)

    def tracking(self, horizon=None):
        steps = [
            step
            for step in self.loss_steps
            if horizon is None or not isinstance(step, int) or step <= horizon
        ]
        return {
            "loss": {"steps": steps, "examples": self.loss_examples},
            "accuracy": {"steps": []},
        }


@dataclass(frozen=True)
class RunResult:
    """Completion, metrics, and artifacts produced by one execution attempt."""

    completed: bool
    directory: Path
    completed_steps: int
    metrics: dict
    checkpoint: Path | None


def train_run(
    model,
    rows: list[dict],
    *,
    spec: RunSpec,
    settings: RunSettings,
    pad_id: int,
    directory: Path,
    budget: Budget,
    metadata,
    evaluate=None,
    evaluation_steps=(),
    stop_step: int | None = None,
    reports=Path("reports"),
    device="cuda",
) -> RunResult:
    """Train an initialized model on rows containing input_ids and labels.

    Returns RunResult with progress, summary metrics, and the saved checkpoint path.
    A budget interruption returns completed=False and the last checkpoint's step.
    """
    config = dict(settings.config(spec), pad_id=pad_id)
    horizon = config["epochs"] * math.ceil(len(rows) / config["batch_size"])
    target = horizon if stop_step is None else stop_step
    if not 1 <= target <= horizon:
        raise ValueError("stop_step must be within the full training horizon")
    write_metadata(directory, metadata)
    summary = {}
    with budget_signals(budget), record_invocation(directory, reports, budget) as attempt:
        summary = train(
            model,
            rows,
            config,
            spec.seed,
            target,
            directory,
            budget,
            metadata,
            device,
            evaluation_steps=evaluation_steps,
            evaluate=evaluate,
        )
        attempt["status"] = "complete"
    checkpoint = directory / "checkpoint.pt"
    completed = summary.get("completed_steps", 0)
    if not summary and checkpoint.exists():
        completed = torch.load(checkpoint, map_location="cpu", weights_only=False)["step"]
    return RunResult(
        attempt["status"] == "complete",
        directory,
        completed,
        summary,
        checkpoint if checkpoint.exists() else None,
    )


def evaluate_run(model, rows, *, evaluate, directory, budget, metadata, reports=Path("reports")):
    """Evaluate a supplied model and rows, saving the evaluator's returned metrics."""
    write_metadata(directory, metadata)
    metrics = {}
    with budget_signals(budget), record_invocation(directory, reports, budget) as attempt:
        metrics = evaluate(model, rows, directory, budget)
        write_json(directory / "metrics.json", metrics)
        attempt["status"] = "complete"
    return RunResult(attempt["status"] == "complete", directory, 0, metrics, None)


def load_checkpoint(path, *, expected_metadata, expected_steps):
    """Load adapter state after checking the checkpoint's identity and completed steps."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["metadata"] != expected_metadata or checkpoint["step"] != expected_steps:
        raise ValueError("checkpoint settings, code, data, or completed steps differ")
    return checkpoint["adapters"]
