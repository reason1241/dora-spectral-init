"""Training updates, scheduled measurements, and resumable adapter checkpoints."""

import contextlib
import json
import math
import random
import time

import torch
from torch.nn import functional as F

from dora_spectral.adapters.model import adapter_state, load_adapter_state
from dora_spectral.common.io import write_json as write_json
from dora_spectral.common.schedules import resolve_steps
from dora_spectral.common.streams import data_order_stream
from dora_spectral.engine.data import collate
from dora_spectral.engine.diagnostics import MovementRecorder, counterfactual


class NumericalFailure(RuntimeError):
    """Nonfinite training arithmetic makes a candidate unusable."""


class BudgetExpired(RuntimeError):
    pass


class Budget:
    def __init__(self, seconds, previous=0):
        self.seconds = seconds
        self.previous = previous
        self.start = time.monotonic()
        self.cancelled = False

    @property
    def elapsed(self):
        return self.previous + time.monotonic() - self.start

    def check(self, reserve=0):
        if self.cancelled or self.elapsed + reserve >= self.seconds:
            raise BudgetExpired("run time budget reached; remaining work is unfinished")


def training_records(path, repair=False):
    """Recover only an incomplete final log line; retain it as explicit recovery evidence."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    records = []
    for index, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError(f"corrupt training log before final line: {path}") from None
            if repair:
                with (path.parent / "training-log-recovery.jsonl").open("a") as handle:
                    handle.write(
                        json.dumps({"discarded_partial_line": line, "line_number": index + 1})
                        + "\n"
                    )
                temporary = path.with_suffix(".repair.tmp")
                temporary.write_text("".join(json.dumps(row) + "\n" for row in records))
                temporary.replace(path)
    return records


@contextlib.contextmanager
def measure_time(totals, name, device="cuda"):
    """Accumulate non-overlapping phase durations, including interrupted work."""
    if device == "cuda":
        torch.cuda.synchronize()
    began = time.monotonic()
    try:
        yield
    finally:
        if device == "cuda":
            torch.cuda.synchronize()
        totals[name] = totals.get(name, 0.0) + time.monotonic() - began


def target_loss(logits, labels):
    """Sum shifted answer-token losses, leaving window normalization to the caller."""
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )


def token_count(batch):
    return int((batch["labels"][:, 1:] != -100).sum())


def epoch_windows(rows, seed, batch_size, epochs):
    generator = random.Random(data_order_stream(seed))
    for _ in range(epochs):
        order = list(range(len(rows)))
        generator.shuffle(order)
        for offset in range(0, len(order), batch_size):
            yield [rows[i] for i in order[offset : offset + batch_size]]


def schedule_multiplier(step, horizon, warmup_fraction):
    warmup = max(1, math.ceil(horizon * warmup_fraction))
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, horizon - warmup)))


def save_checkpoint(path, model, optimizer, step, metadata):
    adapters = adapter_state(model)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "adapters": adapters,
            "optimizer": optimizer.state_dict(),
            "step": step,
            "metadata": metadata,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python_rng": random.getstate(),
        },
        temporary,
    )
    temporary.replace(path)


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
    overfit=False,
    *,
    evaluation_steps=(),
    evaluate=None,
):
    """Train to steps; evaluate(step, progress) runs at startup and measurement boundaries."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=config["learning_rate"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0
    )
    horizon = math.ceil(len(rows) / config["batch_size"]) * config["epochs"]
    windows = epoch_windows(rows, seed, config["batch_size"], config["epochs"])
    if overfit:
        windows = (rows for _ in range(steps))
        horizon = steps
    path = directory / "checkpoint.pt"
    directory.mkdir(parents=True, exist_ok=True)
    start_step = 0
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=False)
        if saved["metadata"] != metadata:
            raise ValueError("checkpoint protocol mismatch")
        load_adapter_state(model, saved["adapters"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step = saved["step"]
        if start_step > steps:
            raise ValueError("checkpoint is beyond the requested training target")
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
        random.setstate(saved["python_rng"])
    timing_path = directory / "training-timing.json"
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else {}

    def checkpoint(completed):
        with measure_time(timings, "checkpoint_io", device):
            save_checkpoint(path, model, optimizer, completed, metadata)

    history = []
    log_path = directory / "training.jsonl"
    previous_seconds = 0
    previous_records = []
    if log_path.exists():
        previous_records = training_records(log_path, repair=True)
        previous_seconds = max((row["elapsed_seconds"] for row in previous_records), default=0)
    elapsed_path = directory / "training-elapsed.json"
    if elapsed_path.exists():
        previous_seconds = max(previous_seconds, json.loads(elapsed_path.read_text())["seconds"])
    committed = {row["step"]: row for row in previous_records if row["step"] <= start_step}
    examples_seen = sum(row.get("examples", 0) for row in committed.values())
    tokens_seen = sum(row.get("supervised_tokens", 0) for row in committed.values())
    model.config.use_cache = False
    model.train()
    recorder = (
        MovementRecorder(
            model,
            directory,
            horizon,
            resolve_steps(
                [
                    v
                    for v in config.get("diagnostic_steps", [0, 1, 10, 50, 100])
                    if not isinstance(v, int) or v <= horizon
                ],
                horizon,
                math.ceil(len(rows) / config["batch_size"]),
            ),
        )
        if config.get("diagnostics", False)
        else None
    )
    if recorder and start_step == 0:
        with measure_time(timings, "diagnostics", device):
            recorder.record(0)
    probe_steps = {0, 50, 100} if config.get("counterfactuals", False) else set()
    probe_batch = collate(rows[:2], config["pad_id"], device) if probe_steps else None

    def probe(step):
        if step in probe_steps:
            budget.check(reserve=60)
            previous_rates = [group["lr"] for group in optimizer.param_groups]
            for group in optimizer.param_groups:
                group["lr"] = config["learning_rate"] * schedule_multiplier(
                    step, horizon, config["warmup_fraction"]
                )
            try:
                result = counterfactual(
                    model,
                    optimizer,
                    probe_batch,
                    lambda logits, labels: target_loss(logits, labels) / token_count(probe_batch),
                )
            finally:
                for group, rate in zip(optimizer.param_groups, previous_rates, strict=True):
                    group["lr"] = rate
            with (directory / "counterfactuals.jsonl").open("a") as handle:
                handle.write(json.dumps({"step": step, **result}) + "\n")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    began = time.monotonic()
    evaluation_seconds = 0.0
    measurement_steps = set(evaluation_steps)

    def elapsed():
        return previous_seconds + time.monotonic() - began - evaluation_seconds

    def measurement(completed):
        nonlocal evaluation_seconds
        if evaluate is None:
            return
        # Commit before evaluating so interrupted measurements can resume at this state.
        if completed in measurement_steps:
            checkpoint(completed)
        progress = {
            "seconds": elapsed(),
            "phase_seconds": timings.copy(),
            "cumulative_examples": examples_seen,
            "cumulative_supervised_tokens": tokens_seen,
        }
        started = time.monotonic()
        try:
            evaluate(completed, progress)
        finally:
            evaluation_seconds += time.monotonic() - started

    try:
        measurement(start_step)
        # An interruption may have committed an update before its probe could finish.
        # Revisit a probe at the restored state; repeated records retain retry evidence.
        with measure_time(timings, "diagnostics", device):
            probe(start_step)
        for step, window in enumerate(windows):
            if step < start_step:
                continue
            if step >= steps:
                break
            budget.check(reserve=60)
            if recorder:
                with measure_time(timings, "diagnostics", device):
                    recorder.before(step)
            with measure_time(timings, "training", device):
                optimizer.zero_grad(set_to_none=True)
                lr = config["learning_rate"] * schedule_multiplier(
                    step, horizon, config["warmup_fraction"]
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                total_tokens = sum(
                    sum(token != -100 for token in row["labels"][1:]) for row in window
                )
                loss_value, active, padded = 0.0, 0, 0
                if not total_tokens:
                    raise ValueError("empty answer-token accumulation window")
                for offset in range(0, len(window), config["microbatch_size"]):
                    budget.check(reserve=30)
                    batch = collate(
                        window[offset : offset + config["microbatch_size"]],
                        config["pad_id"],
                        device,
                    )
                    logits = model(
                        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                    ).logits
                    loss = target_loss(logits, batch["labels"]) / total_tokens
                    if not torch.isfinite(loss):
                        raise NumericalFailure("nonfinite training loss")
                    loss.backward()
                    loss_value += loss.item()
                    active += int(batch["attention_mask"].sum())
                    padded += batch["input_ids"].numel()
                try:
                    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                except RuntimeError as error:
                    if "non-finite" in str(error):
                        raise NumericalFailure("nonfinite gradient norm") from error
                    raise
                optimizer.step()
            if recorder:
                with measure_time(timings, "diagnostics", device):
                    recorder.record(step + 1)
            if device == "cuda":
                torch.cuda.synchronize()
            examples_seen += len(window)
            tokens_seen += total_tokens
            record = {
                "step": step + 1,
                "examples": len(window),
                "supervised_tokens": total_tokens,
                "cumulative_examples": examples_seen,
                "cumulative_supervised_tokens": tokens_seen,
                "training_seconds": timings.get("training", 0.0),
                "answer_nll": loss_value,
                "lr": lr,
                "gradient_norm": norm.item(),
                "clipped": norm.item() > 1,
                "active_tokens": active,
                "padded_tokens": padded,
                "elapsed_seconds": elapsed(),
            }
            history.append(record)
            with (directory / "training.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            write_json(directory / "budget-progress.json", {"spent_seconds": budget.elapsed})
            if (step + 1) % 25 == 0:
                checkpoint(step + 1)
            print(f"{directory.name}: step {step + 1}/{steps}, NLL {loss_value:.4f}", flush=True)
            # Commit the step/log/checkpoint before budget checks in optional probes.
            # Otherwise a post-update interruption would label updated weights step-1.
            with measure_time(timings, "diagnostics", device):
                probe(step + 1)
            if step + 1 in measurement_steps:
                measurement(step + 1)
    except BudgetExpired:
        # Discard a partial accumulation window; preserve the last completed update.
        completed = history[-1]["step"] if history else start_step
        checkpoint(completed)
        raise
    finally:
        write_json(timing_path, timings)
        write_json(elapsed_path, {"seconds": elapsed()})
    completed = history[-1]["step"] if history else start_step
    checkpoint(completed)
    write_json(timing_path, timings)
    write_json(elapsed_path, {"seconds": elapsed()})
    result = {
        "completed_steps": completed,
        "seconds": elapsed(),
        "phase_seconds": timings.copy(),
        "cumulative_examples": examples_seen,
        "cumulative_supervised_tokens": tokens_seen,
        "initial_nll": None,
        "final_nll": None,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else 0,
    }
    records = training_records(log_path)
    # Deduplicate records in case an infrastructure interruption rolled back a checkpoint.
    records = list({row["step"]: row for row in records}.values())
    records = sorted(
        (row for row in records if row["step"] <= completed), key=lambda row: row["step"]
    )
    result.update(
        initial_nll=records[0]["answer_nll"] if records else None,
        final_nll=records[-1]["answer_nll"] if records else None,
        active_tokens_per_second=sum(row["active_tokens"] for row in records)
        / max(result["seconds"], 1e-12),
        padded_tokens_per_second=sum(row["padded_tokens"] for row in records)
        / max(result["seconds"], 1e-12),
        clipping_fraction=sum(row["clipped"] for row in records) / len(records) if records else 0,
    )
    write_json(directory / "training-summary.json", result)
    return result
