"""Prepare data or train and score one explicitly selected experiment condition."""

import argparse
import contextlib
import hashlib
import json
import math
import signal
import time
from pathlib import Path

import torch
import yaml

from dora_spectral.adapters.model import CONDITIONS, attach
from dora_spectral.engine.tracking import record_evaluation, train_with_tracking
from dora_spectral.engine.training import (
    Budget,
    train,
    write_json,
)
from dora_spectral.evaluation import answer_nll
from dora_spectral.models import load_model
from dora_spectral.tasks.gsm8k import evaluate_gsm8k as evaluate
from dora_spectral.tasks.gsm8k_data import load_prepared, prepare, prepare_test
from dora_spectral.workflows.config import validate_config
from dora_spectral.workflows.records import record_invocation, run_metadata, write_metadata


def require_gpu():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("run requires a GPU with native BF16 support")


@contextlib.contextmanager
def phase_time(invocation, name):
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    began = time.monotonic()
    try:
        yield
    finally:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        invocation.setdefault("phase_seconds", {})[name] = time.monotonic() - began


def run(args, config):
    from transformers import AutoTokenizer

    prepared, examples = load_prepared(config, args.data)
    if getattr(args, "track", False) and args.split != "development":
        raise ValueError("tracking is only supported on the development split")
    if args.directory.resolve() == args.data.resolve():
        raise ValueError("use a separate output directory for each candidate")
    if not math.isfinite(args.lr) or not math.isfinite(args.gamma) or args.gamma <= 0:
        raise ValueError("learning rate and scale must be finite and positive")
    if not math.isfinite(args.seconds):
        raise ValueError("time budget must be finite")
    if args.evaluation_count is not None and args.evaluation_count <= 0:
        raise ValueError("evaluation count must be positive")
    config = dict(
        config,
        learning_rate=args.lr,
        gamma=args.gamma,
        counterfactuals=getattr(args, "counterfactuals", False),
    )
    horizon = math.ceil(len(examples["train"]) / config["batch_size"]) * config["epochs"]
    steps = horizon if args.steps is None else args.steps
    if not 1 <= steps <= horizon or args.seconds <= 120 or args.lr <= 0:
        raise ValueError("invalid steps, time budget, or learning rate")
    validate_config(config, horizon, math.ceil(len(examples["train"]) / config["batch_size"]))
    if getattr(args, "track", False):
        config["tracking_enabled"] = True
    require_gpu()
    metadata = run_metadata(config, args.condition, args.seed, prepared)
    write_metadata(args.directory, metadata)
    budget = Budget(args.seconds)

    def stop(signum, frame):
        # Stop at a safe accumulation boundary, never halfway through optimizer.step().
        budget.cancelled = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with record_invocation(
        args.directory,
        args.reports,
        budget,
        target_steps=steps,
        split=args.split,
        evaluation_count=args.evaluation_count,
    ) as invocation:
        tokenizer = AutoTokenizer.from_pretrained(
            config["model"], revision=config["model_revision"]
        )
        tokenizer.pad_token = tokenizer.eos_token
        config["pad_id"] = tokenizer.pad_token_id
        with phase_time(invocation, "model_loading"):
            model = load_model(
                config["model"],
                revision=prepared["model_revision"],
                device="cuda",
                attention_backend=config["attention_backend"],
                gradient_checkpointing=config["gradient_checkpointing"],
            )
        # Revision/rank cache is shared across candidate output directories.
        cache = args.data / "svd" / prepared["model_revision"] / str(config["rank"])
        with phase_time(invocation, "initialization"):
            audit = attach(model, args.condition, config["rank"], args.gamma, args.seed, cache)
        write_json(args.directory / "initialization.json", audit)
        schedule = None
        timing_files = ("training-timing.json", "evaluation-timing.json")
        before = {
            name: json.loads((args.directory / name).read_text())
            if (args.directory / name).exists()
            else {}
            for name in timing_files
        }
        try:
            with phase_time(invocation, "training_and_checkpoint_io"):
                if config.get("tracking_enabled"):
                    schedule = train_with_tracking(
                        model,
                        tokenizer,
                        examples["train"],
                        examples["development"],
                        config,
                        args.seed,
                        steps,
                        args.directory,
                        budget,
                        metadata,
                    )
                else:
                    train(
                        model,
                        examples["train"],
                        config,
                        args.seed,
                        steps,
                        args.directory,
                        budget,
                        metadata,
                    )
        finally:
            if (args.directory / "training-timing.json").exists():
                phases = invocation["phase_seconds"]
                elapsed = phases.pop("training_and_checkpoint_io")
                measured = 0.0
                for name in timing_files:
                    path = args.directory / name
                    after = json.loads(path.read_text()) if path.exists() else {}
                    for phase, total in after.items():
                        delta = max(0, total - before[name].get(phase, 0))
                        key = f"tracking_{phase}" if name.startswith("evaluation") else phase
                        phases[key] = delta
                        measured += delta
                phases["training_overhead"] = max(0, elapsed - measured)
        evaluation_dir = args.directory / f"{args.split}-step-{steps}"
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        rows = examples[args.split]
        with phase_time(invocation, "answer_nll"):
            nll = answer_nll(model, rows, config, budget)
        scored = rows[: args.evaluation_count] if args.evaluation_count else rows
        with phase_time(invocation, "generation"):
            result = evaluate(model, tokenizer, scored, config, evaluation_dir, budget)
        write_json(evaluation_dir / "metrics.json", dict(result, answer_nll=nll))
        if schedule is not None:
            with phase_time(invocation, "tracking_endpoint"):
                record_evaluation(
                    model,
                    tokenizer,
                    rows,
                    config,
                    schedule,
                    steps,
                    args.directory,
                    budget,
                    existing={
                        "metrics": dict(result, answer_nll=nll),
                        "predictions": json.loads(
                            (evaluation_dir / "predictions.json").read_text()
                        ),
                    },
                    existing_nll_seconds=invocation["phase_seconds"]["answer_nll"],
                )
        invocation["status"] = "complete"
    return 0 if invocation["status"] == "complete" else 1


def score_test(args, config):
    from transformers import AutoTokenizer

    from dora_spectral.adapters.model import load_adapter_state
    from dora_spectral.workflows.study import authorize_test, read_study

    manifest = read_study(args.study, check_versions=True)
    authorize_test(args.study, manifest)
    if config != manifest["config"]:
        raise ValueError("official-test shared configuration differs from frozen study")
    prepared, _ = load_prepared(config, args.data)
    require_gpu()
    if args.base:
        condition, seed = "BASE", 0
        checkpoint = None
    else:
        checkpoint = torch.load(
            args.checkpoint / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        saved = checkpoint["metadata"]
        condition, seed = saved["condition"], saved["seed"]
        expected_path = args.study / f"confirmation/{condition}-s{seed}"
        if args.checkpoint.resolve() != expected_path.resolve():
            raise ValueError("use the locked study's confirmation checkpoint directory")
        selected = json.loads((args.study / "selection.json").read_text())["winners"][condition]
        if saved != run_metadata(saved["config"], condition, seed, prepared):
            raise ValueError("checkpoint code, environment, or data no longer matches")
        if seed not in manifest["confirmation_seeds"] or checkpoint["step"] != manifest["horizon"]:
            raise ValueError("official testing requires a completed confirmation checkpoint")
        if any(saved["config"][key] != selected[key] for key in ("learning_rate", "gamma")):
            raise ValueError("checkpoint is not the locked selected configuration")
        config = saved["config"].copy()
    metadata = run_metadata(config, condition, seed, prepared)
    metadata["selection_sha256"] = hashlib.sha256(
        (args.study / "selection.json").read_bytes()
    ).hexdigest()
    if checkpoint is not None:
        metadata["checkpoint_sha256"] = hashlib.sha256(
            (args.checkpoint / "checkpoint.pt").read_bytes()
        ).hexdigest()
    write_metadata(args.directory, metadata)
    budget = Budget(args.seconds)
    with record_invocation(args.directory, args.reports, budget, split="test") as invocation:
        rows, test_metadata = prepare_test(config, args.data)
        write_json(args.directory / "test-prepared.json", test_metadata)
        tokenizer = AutoTokenizer.from_pretrained(
            config["model"], revision=config["model_revision"]
        )
        tokenizer.pad_token = tokenizer.eos_token
        config = dict(config, pad_id=tokenizer.pad_token_id)
        with phase_time(invocation, "model_loading"):
            model = load_model(
                config["model"],
                revision=prepared["model_revision"],
                device="cuda",
                attention_backend=config["attention_backend"],
                gradient_checkpointing=config["gradient_checkpointing"],
            )
        if checkpoint is not None:
            cache = args.data / "svd" / prepared["model_revision"] / str(config["rank"])
            with phase_time(invocation, "initialization_and_checkpoint_loading"):
                attach(model, condition, config["rank"], config["gamma"], seed, cache)
                load_adapter_state(model, checkpoint["adapters"])
        with phase_time(invocation, "answer_nll"):
            nll = answer_nll(model, rows, config, budget)
        with phase_time(invocation, "generation"):
            result = evaluate(model, tokenizer, rows, config, args.directory, budget)
        write_json(args.directory / "metrics.json", dict(result, answer_nll=nll))
        invocation["status"] = "complete"
    return 0 if invocation["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--data", type=Path, default=Path("runs/data"))
    cell = commands.add_parser("run")
    cell.add_argument("--data", type=Path, default=Path("runs/data"))
    cell.add_argument("--directory", type=Path, required=True)
    cell.add_argument(
        "--reports", type=Path, default=Path("reports"), help="small-result report root"
    )
    cell.add_argument("--condition", choices=CONDITIONS, required=True)
    cell.add_argument("--seed", type=int, required=True)
    cell.add_argument("--lr", type=float, required=True)
    cell.add_argument("--gamma", type=float, default=1)
    cell.add_argument("--track", action="store_true", help="record configured development curves")
    cell.add_argument("--steps", type=int, help="total completed steps; resume to this target")
    cell.add_argument("--seconds", type=float, required=True, help="time cap for this invocation")
    cell.add_argument("--split", choices=("pilot", "development"), default="pilot")
    cell.add_argument("--evaluation-count", type=int, help="score first N saved split IDs")
    cell.add_argument(
        "--counterfactuals", action="store_true", help="dedicated shared-state DoRA diagnostics"
    )
    score = commands.add_parser("score-test", help="evaluate locked confirmation checkpoints")
    score.add_argument("--study", type=Path, required=True)
    score.add_argument("--data", type=Path, default=Path("runs/data"))
    score.add_argument("--checkpoint", type=Path)
    score.add_argument("--base", action="store_true")
    score.add_argument("--directory", type=Path, required=True)
    score.add_argument("--reports", type=Path, default=Path("reports"))
    score.add_argument("--seconds", type=float, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.command == "prepare":
        prepare(config, args.data)
        return 0
    if args.command == "score-test":
        if args.base == (args.checkpoint is not None) or args.seconds <= 120:
            parser.error("choose exactly one of --base / --checkpoint, and seconds > 120")
        return score_test(args, config)
    return run(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
