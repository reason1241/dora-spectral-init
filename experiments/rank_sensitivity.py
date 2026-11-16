"""Compare fixed-setting spectral and matched-random adapters across ranks."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from dora_spectral.adapters.model import attach
from dora_spectral.common.io import read_json, write_json
from dora_spectral.data.datasets import GSM8K, load_prepared, prepare, prepare_test
from dora_spectral.evaluation import evaluate_run
from dora_spectral.execution import session
from dora_spectral.measurements import evaluation_callback
from dora_spectral.measurements.gsm8k import Measurements, score
from dora_spectral.models import load_components, require_gpu
from dora_spectral.notifications import stage_alerts
from dora_spectral.reporting.report import analyze
from dora_spectral.reporting.results import finished
from dora_spectral.runs import RunSettings, RunSpec
from dora_spectral.tracking import freeze, record_environment, run_metadata
from dora_spectral.training import BudgetExpired, latest_checkpoint, load_checkpoint, train
from dora_spectral.tuning import digest

CONDITIONS = ("A-S", "A-R", "D-S", "D-R")
SEEDS = (101, 202, 303)
LEARNING_RATE = 1e-4
GAMMA = 1.0
SETTINGS = RunSettings(
    model="Qwen/Qwen2.5-1.5B",
    model_revision="8faed761d45a263340a0528343f099c05c9a4323",
)
MEASUREMENTS = Measurements()
TRAINING_DATA = GSM8K
EVALUATION_DATA = GSM8K


def run_plan(ranks, conditions=CONDITIONS, seeds=SEEDS):
    """Return one specification per requested rank, seed, and condition."""
    return [
        RunSpec(rank, seed, condition, LEARNING_RATE, GAMMA)
        for rank in ranks
        for seed in seeds
        for condition in conditions
    ]


def training_config(spec):
    return SETTINGS.config(spec)


def initialize(directory, config, prepared, examples, *, seeds, epoch_counts):
    epoch = math.ceil(len(examples["train"]) / config["batch_size"])
    settings = freeze(
        directory / "settings.json",
        {
            "schema_version": 4,
            "experiment": "rank-sensitivity",
            "config": config,
            "data_sha256": prepared["examples_sha256"],
            "datasets": prepared.get("datasets", {}),
            "conditions": list(CONDITIONS),
            "confirmation_seeds": list(seeds),
            "learning_rate": LEARNING_RATE,
            "gamma": GAMMA,
            "epoch_evaluation_counts": list(epoch_counts),
            "epoch_steps": epoch,
            "horizon": epoch * config["epochs"],
            "test_count": 1319,
            "measurement_plans": {
                "confirmation": MEASUREMENTS.plan(epoch, config["epochs"], examples["development"])
            },
        },
    )
    record_environment(directory)
    return settings


def metadata_for(config, spec, prepared, settings_path):
    return dict(
        run_metadata(config, spec.condition, spec.seed, prepared),
        settings_sha256=digest(settings_path),
    )


def train_one(spec, examples, prepared, data, directory, budget, *, settings_path):
    """Build one adapter model and train it with the experiment's development evaluator."""
    config = training_config(spec)
    metadata = metadata_for(config, spec, prepared, settings_path)
    metadata["measurement_plan"] = read_json(settings_path)["measurement_plans"]["confirmation"]
    model, tokenizer = load_components(config)
    cache = data / "svd" / config["model_revision"] / str(spec.rank)
    model, audit = attach(model, spec.condition, spec.rank, spec.gamma, spec.seed, cache)
    write_json(directory / "initialization.json", audit)
    steps, evaluate = evaluation_callback(
        model,
        tokenizer,
        datasets={"gsm8k": examples["development"]},
        plan=metadata["measurement_plan"],
        config=config,
        directory=directory,
        budget=budget,
    )
    return train(
        model,
        examples["train"],
        config,
        spec.seed,
        math.ceil(len(examples["train"]) / config["batch_size"]) * config["epochs"],
        directory,
        budget,
        metadata,
        evaluation_steps=steps,
        evaluate=evaluate,
        tokenizer=tokenizer,
    )


def test_one(spec, prepared, settings, data, directory, budget, *, checkpoint=None, settings_path):
    """Build a base or adapter model, restore its checkpoint, and score official-test rows."""
    config = dict(
        settings["config"], rank=spec.rank, learning_rate=spec.learning_rate, gamma=spec.gamma
    )
    metadata = metadata_for(config, spec, prepared, settings_path)
    if spec.condition != "BASE":
        if checkpoint is None or not checkpoint.is_dir():
            raise ValueError("a completed adapter checkpoint is required before test access")
        if not finished(checkpoint.parent):
            raise ValueError("adapter training must be complete before test access")
        metadata["measurement_plan"] = settings["measurement_plans"]["confirmation"]
    model, tokenizer = load_components(config)
    if spec.condition != "BASE":
        cache = data / "svd" / config["model_revision"] / str(spec.rank)
        model, _ = attach(model, spec.condition, spec.rank, spec.gamma, spec.seed, cache)
        load_checkpoint(
            checkpoint, model, expected_metadata=metadata, expected_steps=settings["horizon"]
        )
    config["pad_id"] = tokenizer.pad_token_id
    rows, test_metadata = prepare_test(config, data)
    write_json(directory / "test-prepared.json", test_metadata)

    def evaluate(model, rows, directory, budget):
        return score(model, tokenizer, rows, config, directory, budget)

    return evaluate_run(
        model,
        rows,
        evaluate=evaluate,
        directory=directory,
        budget=budget,
        metadata=metadata,
    )


def execute(args, next_budget):
    data = args.directory / "data"
    if args.command in ("prepare", "run"):
        prepare(training_config(run_plan([args.ranks[0]])[0]), data, TRAINING_DATA, EVALUATION_DATA)
    for rank in args.ranks:
        directory = args.directory / f"rank-{rank}"
        if args.command == "analyze":
            analyze(directory, read_json(directory / "settings.json"), args.resamples)
            continue
        config = training_config(run_plan([rank])[0])
        prepared, examples = load_prepared(config, data, TRAINING_DATA, EVALUATION_DATA)
        settings = initialize(
            directory,
            config,
            prepared,
            examples,
            seeds=SEEDS,
            epoch_counts=MEASUREMENTS.epoch_counts,
        )
        jobs = run_plan([rank], args.conditions, args.seeds)
        if args.command in ("train", "run"):
            require_gpu()
            for spec in jobs:
                root = directory / "confirmation" / spec.name
                if not finished(root):
                    train_one(
                        spec,
                        examples,
                        prepared,
                        data,
                        root,
                        next_budget(),
                        settings_path=directory / "settings.json",
                    )
        if args.command in ("test", "run"):
            require_gpu()
            for spec in [RunSpec(rank, 0, "BASE", LEARNING_RATE, GAMMA), *jobs]:
                root = (
                    directory / "test" / spec.name
                    if spec.condition != "BASE"
                    else directory / "test/BASE"
                )
                if not finished(root):
                    checkpoint = (
                        latest_checkpoint(directory / "confirmation" / spec.name)
                        if spec.condition != "BASE"
                        else None
                    )
                    test_one(
                        spec,
                        prepared,
                        settings,
                        data,
                        root,
                        next_budget(),
                        checkpoint=checkpoint,
                        settings_path=directory / "settings.json",
                    )
        if (
            args.command == "run"
            and set(args.conditions) == set(CONDITIONS)
            and set(args.seeds) == set(SEEDS)
        ):
            analyze(directory, settings, args.resamples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "test", "analyze", "run"))
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=list(CONDITIONS))
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--directory", type=Path, default=Path("outputs/rank-sensitivity"))
    parser.add_argument("--wall-hours", type=float, default=16)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (
        min(args.ranks) < 1
        or any(len(set(v)) != len(v) for v in (args.ranks, args.conditions, args.seeds))
        or not math.isfinite(args.wall_hours)
        or args.wall_hours <= 0
        or args.resamples < 100
    ):
        parser.error("use distinct ranks/conditions/seeds, positive hours, and >=100 resamples")
    if args.dry_run:
        print(
            json.dumps(
                [asdict(spec) for spec in run_plan(args.ranks, args.conditions, args.seeds)],
                indent=2,
            )
        )
        return 0
    with stage_alerts(f"rank-sensitivity {args.command} ({args.directory.name})") as stage:
        with session(args.directory, args.wall_hours) as next_budget:
            try:
                execute(args, next_budget)
            except BudgetExpired as error:
                print(error)
                stage.outcome = "stopped at the allocation boundary"
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
