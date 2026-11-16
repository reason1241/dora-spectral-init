"""Compare fixed-setting spectral and matched-random adapters across ranks."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from dora_spectral.adapters.model import attach, load_adapter_state
from dora_spectral.common.provenance import execution_hashes
from dora_spectral.engine.training import BudgetExpired, write_json
from dora_spectral.models import load_components, require_gpu
from dora_spectral.reporting.fixed_setting_report import analyze_fixed
from dora_spectral.reporting.results import finished, read_json
from dora_spectral.tasks.datasets import GSM8K, load_prepared, prepare, prepare_test
from dora_spectral.workflows.execution import (
    initialize,
    require_validation,
    session,
    validate_rank,
)
from dora_spectral.workflows.gsm8k_evaluation import development_evaluator, score
from dora_spectral.workflows.records import run_metadata
from dora_spectral.workflows.runs import (
    Measurements,
    RunSettings,
    RunSpec,
    evaluate_run,
    load_checkpoint,
    train_run,
)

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


def training_config(spec, train_rows=None):
    horizon = (
        None
        if train_rows is None
        else math.ceil(len(train_rows) / SETTINGS.batch_size) * SETTINGS.epochs
    )
    return dict(
        SETTINGS.config(spec),
        conditions=list(CONDITIONS),
        tracking=MEASUREMENTS.tracking(horizon),
        counterfactuals=False,
    )


def metadata_for(config, spec, prepared, settings):
    return dict(
        run_metadata(config, spec.condition, spec.seed, prepared, sources=execution_hashes()),
        experiment_sha256=settings["experiment_sha256"],
    )


def train_one(spec, examples, prepared, settings, data, directory, budget, reports):
    """Build one adapter model and train it with the experiment's development evaluator."""
    config = training_config(spec, examples["train"])
    metadata = metadata_for(config, spec, prepared, settings)
    model, tokenizer = load_components(config)
    config["pad_id"] = tokenizer.pad_token_id
    cache = data / "svd" / config["model_revision"] / str(spec.rank)
    audit = attach(model, spec.condition, spec.rank, spec.gamma, spec.seed, cache)
    write_json(directory / "initialization.json", audit)
    steps, evaluate = development_evaluator(
        model,
        tokenizer,
        examples["train"],
        examples["development"],
        config=config,
        measurements=MEASUREMENTS,
        directory=directory,
        budget=budget,
    )
    return train_run(
        model,
        examples["train"],
        spec=spec,
        settings=SETTINGS,
        pad_id=tokenizer.pad_token_id,
        directory=directory,
        budget=budget,
        metadata=metadata,
        evaluate=evaluate,
        evaluation_steps=steps,
        reports=reports,
    )


def test_one(
    spec, prepared, settings, data, directory, budget, reports, *, checkpoint=None, settings_path
):
    """Build a base or adapter model, restore its checkpoint, and score official-test rows."""
    config = dict(
        settings["config"], rank=spec.rank, learning_rate=spec.learning_rate, gamma=spec.gamma
    )
    metadata = metadata_for(config, spec, prepared, settings)
    model, tokenizer = load_components(config)
    if checkpoint is not None:
        cache = data / "svd" / config["model_revision"] / str(spec.rank)
        attach(model, spec.condition, spec.rank, spec.gamma, spec.seed, cache)
        state = load_checkpoint(
            checkpoint, expected_metadata=metadata, expected_steps=settings["horizon"]
        )
        load_adapter_state(model, state)
        metadata["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    metadata["settings_sha256"] = hashlib.sha256(settings_path.read_bytes()).hexdigest()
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
        reports=reports,
    )


def execute(args, next_budget):
    data = args.directory / "data"
    if args.command in ("prepare", "run"):
        prepare(training_config(run_plan([args.ranks[0]])[0]), data, TRAINING_DATA, EVALUATION_DATA)
    for rank in args.ranks:
        directory = args.directory / f"rank-{rank}"
        if args.command == "analyze":
            analyze_fixed(directory, read_json(directory / "settings.json"), args.resamples)
            continue
        config = training_config(run_plan([rank])[0])
        prepared, examples = load_prepared(config, data, TRAINING_DATA, EVALUATION_DATA)
        config = training_config(run_plan([rank])[0], examples["train"])
        settings = initialize(
            directory,
            config,
            prepared,
            examples,
            seeds=SEEDS,
            epoch_counts=MEASUREMENTS.epoch_counts,
            script=__file__,
        )
        if args.command in ("validate", "run"):
            require_gpu()
            validate_rank(
                directory,
                data,
                config,
                next_budget,
                args.reports,
                prepared_data=(prepared, examples),
            )
        jobs = run_plan([rank], args.conditions, args.seeds)
        if args.command in ("train", "run"):
            require_validation(directory, config, settings)
            require_gpu()
            for spec in jobs:
                root = directory / "confirmation" / spec.name
                if not finished(root):
                    result = train_one(
                        spec, examples, prepared, settings, data, root, next_budget(), args.reports
                    )
                    if not result.completed:
                        raise BudgetExpired(
                            f"{spec.name}: stopped at step {result.completed_steps}"
                        )
        if args.command in ("test", "run"):
            all_jobs = run_plan([rank])
            if not all(finished(directory / "confirmation" / spec.name) for spec in all_jobs):
                raise ValueError("all paired training runs must finish before test access")
            require_gpu()
            for spec in [RunSpec(rank, 0, "BASE", LEARNING_RATE, GAMMA), *jobs]:
                root = (
                    directory / "test" / spec.name
                    if spec.condition != "BASE"
                    else directory / "test/BASE"
                )
                if not finished(root):
                    checkpoint = (
                        directory / "confirmation" / spec.name / "checkpoint.pt"
                        if spec.condition != "BASE"
                        else None
                    )
                    result = test_one(
                        spec,
                        prepared,
                        settings,
                        data,
                        root,
                        next_budget(),
                        args.reports,
                        checkpoint=checkpoint,
                        settings_path=directory / "settings.json",
                    )
                    if not result.completed:
                        raise BudgetExpired(f"{spec.name}: testing interrupted")
        if args.command == "run":
            analyze_fixed(directory, settings, args.resamples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "validate", "train", "test", "analyze", "run")
    )
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=list(CONDITIONS))
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--directory", type=Path, default=Path("runs/fixed-rank-sweep-v2"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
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
    with session(args.directory, args.wall_hours) as next_budget:
        try:
            execute(args, next_budget)
        except BudgetExpired as error:
            print(error)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
