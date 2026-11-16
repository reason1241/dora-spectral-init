"""Stock Trainer and PEFT checkpoints with scheduled research measurements."""

import math
import shutil
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

from dora_spectral.common.io import read_json, write_json
from dora_spectral.common.streams import data_order_stream


class NumericalFailure(RuntimeError):
    """Nonfinite training or development metrics make a candidate unusable."""


class BudgetExpired(RuntimeError):
    pass


class Budget:
    def __init__(self, seconds, previous=0):
        self.seconds, self.previous = seconds, previous
        self.start = time.monotonic()
        self.cancelled = False

    @property
    def elapsed(self):
        return self.previous + time.monotonic() - self.start

    def check(self, reserve=0):
        if self.cancelled or self.elapsed + reserve >= self.seconds:
            raise BudgetExpired("allocation ended; remaining work is unfinished")


def latest_checkpoint(directory):
    path = get_last_checkpoint(str(directory)) if directory.exists() else None
    return Path(path) if path else None


SNAPSHOT_FILES = ("adapter_model.safetensors", "adapter_config.json")


def save_snapshot(checkpoint, directory):
    """Keep a checkpoint's adapter weights after Trainer rotates the checkpoint away.

    Snapshots hold trained and frozen-initial factors for offline weight analysis;
    nothing in training or reporting reads them. An existing snapshot is left unchanged.
    """
    target = directory / "snapshots" / checkpoint.name.replace("checkpoint-", "step-")
    if target.exists():
        return target
    temporary = target.with_name(target.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    for name in SNAPSHOT_FILES:
        shutil.copy2(checkpoint / name, temporary / name)
    temporary.replace(target)
    return target


def load_checkpoint(path, model, *, expected_metadata, expected_steps):
    """Restore a constructed controlled PeftModel; require the expected run and update."""
    if path is None or not Path(path).is_dir():
        raise ValueError("a completed adapter checkpoint is required")
    path = Path(path)
    if (
        read_json(path.parent / "run.json") != expected_metadata
        or read_json(path / "trainer_state.json")["global_step"] != expected_steps
    ):
        raise ValueError("checkpoint settings, data, or completed steps differ")
    model.load_adapter(str(path), adapter_name="default", is_trainable=True)


class ExperimentMeasurements(TrainerCallback):
    """Measure saved states and request stopping at a target or allocation boundary."""

    def __init__(
        self, directory, rows, batch_size, target, budget, evaluate, steps, snapshot_steps=()
    ):
        self.directory, self.examples = directory, len(rows)
        self.batch_size, self.epoch_steps = batch_size, math.ceil(len(rows) / batch_size)
        self.target, self.budget = target, budget
        self.evaluate, self.steps = evaluate, set(steps)
        self.snapshot_steps = set(snapshot_steps)
        self.interrupted = False

    def progress(self, state):
        epochs, updates = divmod(state.global_step, self.epoch_steps)
        return {
            "cumulative_examples": epochs * self.examples
            + min(updates * self.batch_size, self.examples),
            "cumulative_input_tokens": state.num_input_tokens_seen,
        }

    def measure(self, state):
        if self.evaluate is not None:
            self.evaluate(state.global_step, self.progress(state))

    def on_train_begin(self, args, state, control, **kwargs):
        self.measure(state)

    def on_step_end(self, args, state, control, **kwargs):
        self.interrupted = self.budget.cancelled or self.budget.elapsed + 120 >= self.budget.seconds
        planned = self.steps | self.snapshot_steps
        if state.global_step in planned or state.global_step >= self.target or self.interrupted:
            control.should_save = True
        if state.global_step >= self.target or self.interrupted:
            control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        if any(not math.isfinite(logs[key]) for key in ("loss", "grad_norm") if key in logs):
            raise NumericalFailure("nonfinite training loss or gradient norm")

    def on_save(self, args, state, control, **kwargs):
        state.save_to_json(str(self.directory / "trainer_state.json"))
        if state.global_step in self.snapshot_steps:
            save_snapshot(Path(args.output_dir) / f"checkpoint-{state.global_step}", self.directory)
        if not self.interrupted and state.global_step in self.steps:
            self.measure(state)
        if self.budget.cancelled or self.budget.elapsed + 120 >= self.budget.seconds:
            self.interrupted = True
            control.should_training_stop = True


def train(
    model,
    rows,
    config,
    seed,
    steps,
    directory,
    budget,
    metadata,
    device="cuda",
    *,
    tokenizer,
    evaluation_steps=(),
    evaluate=None,
    snapshot_steps=(),
):
    """Train a controlled PeftModel; return completed steps and library-counted input tokens.

    steps stops screening within the full config['epochs'] scheduler horizon.
    evaluate(step, progress) measures the initial/resumed state and scheduled saved updates.
    snapshot_steps keeps adapter weights at those updates under directory/snapshots.
    """
    from dora_spectral.execution import budget_signals
    from dora_spectral.tracking import record_invocation, write_metadata

    if not isinstance(model, PeftModel):
        raise TypeError("train expects the PeftModel returned by attach")
    directory.mkdir(parents=True, exist_ok=True)
    write_metadata(directory, metadata)
    with (
        budget_signals(budget),
        record_invocation(
            directory,
            budget,
            device=device,
            device_name=torch.cuda.get_device_name() if device == "cuda" else "CPU",
        ),
    ):
        budget.check(reserve=120)
        accumulation, remainder = divmod(config["batch_size"], config["microbatch_size"])
        if remainder or accumulation < 1:
            raise ValueError("batch_size must be a positive multiple of microbatch_size")
        horizon = math.ceil(len(rows) / config["batch_size"]) * config["epochs"]
        if not 1 <= steps <= horizon:
            raise ValueError("steps must be within the full training horizon")
        measurements = ExperimentMeasurements(
            directory,
            rows,
            config["batch_size"],
            steps,
            budget,
            evaluate,
            evaluation_steps,
            snapshot_steps,
        )
        args = TrainingArguments(
            output_dir=str(directory),
            use_cpu=device == "cpu",
            num_train_epochs=config["epochs"],
            per_device_train_batch_size=config["microbatch_size"],
            gradient_accumulation_steps=accumulation,
            learning_rate=config["learning_rate"],
            lr_scheduler_type="cosine",
            warmup_ratio=config["warmup_fraction"],
            optim="adamw_torch",
            weight_decay=0,
            seed=seed,
            data_seed=data_order_stream(seed),
            logging_steps=1,
            logging_nan_inf_filter=False,
            save_steps=500,
            save_total_limit=1,
            include_num_input_tokens_seen="non_padding",
            report_to="none",
            disable_tqdm=True,
            # Backbone dtype is set by the loader; adapters retain FP32 arithmetic.
            bf16=False,
            fp16=False,
        )
        if args.world_size != 1 or args.n_gpu > 1:
            raise ValueError("select one GPU with CUDA_VISIBLE_DEVICES for this recipe")
        model.config.use_cache = False
        tokenizer.padding_side = "right"
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=rows,
            data_collator=DataCollatorForSeq2Seq(tokenizer, model=None, label_pad_token_id=-100),
            callbacks=[measurements],
        )
        checkpoint = latest_checkpoint(directory)
        state = (
            TrainerState.load_from_json(str(checkpoint / "trainer_state.json"))
            if checkpoint
            else None
        )
        if state and state.global_step > steps:
            raise ValueError("checkpoint is beyond the requested training target")
        if state and state.global_step in set(snapshot_steps):
            # Recover a snapshot lost to interruption between checkpoint save and copy.
            save_snapshot(checkpoint, directory)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        output = None
        if state and state.global_step == steps:
            load_checkpoint(checkpoint, model, expected_metadata=metadata, expected_steps=steps)
            trainer.state = state
            measurements.measure(state)
        else:
            output = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
            state = trainer.state
        trainer.save_state()
        summary = {
            "completed_steps": state.global_step,
            **measurements.progress(state),
            "train_runtime": output.metrics["train_runtime"] if output is not None else None,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else 0,
        }
        write_json(directory / "training-summary.json", summary)
        if state.global_step < steps or measurements.interrupted:
            raise BudgetExpired("allocation ended before the requested training target")
        return summary
