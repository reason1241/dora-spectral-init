"""Explicit inputs and execution for one training or evaluation run."""

from dataclasses import asdict, dataclass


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

    def config(self, spec):
        """Return the trainer's configuration for one run specification."""
        return dict(
            asdict(self), rank=spec.rank, learning_rate=spec.learning_rate, gamma=spec.gamma
        )
