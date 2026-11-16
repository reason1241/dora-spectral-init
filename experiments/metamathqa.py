"""Tune and confirm spectral/random LoRA and DoRA on MetaMathQA, evaluating on GSM8K."""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

from dora_spectral.adapters.model import attach, load_adapter_state
from dora_spectral.common.io import read_json, write_json
from dora_spectral.common.provenance import execution_hashes, record_provenance
from dora_spectral.engine.training import BudgetExpired, NumericalFailure
from dora_spectral.models import load_components, require_gpu
from dora_spectral.reporting.results import finished
from dora_spectral.tasks.datasets import GSM8K, METAMATHQA, load_prepared, prepare, prepare_test
from dora_spectral.workflows.execution import require_validation, session, validate_rank
from dora_spectral.workflows.gsm8k_evaluation import score
from dora_spectral.workflows.math_metrics import accuracy_steps, evaluation_callback, metric_path
from dora_spectral.workflows.records import run_metadata, runtime_versions
from dora_spectral.workflows.runs import (
    RunSettings,
    RunSpec,
    evaluate_run,
    load_checkpoint,
    train_run,
)
from dora_spectral.workflows.tuning import (
    candidate_directory,
    completed_run,
    digest,
    freeze,
    read_selection,
    tune_condition,
)

CONDITIONS = ("A-S", "A-R", "D-S", "D-R", "E-S", "E-R", "L0", "D0")
SEEDS = (101, 202, 303, 404, 505, 606)
TUNING_SEED = 10
RANK = 16
GAMMA = 1.0
LEARNING_RATES = (1e-5, 2e-5, 2e-4, 5e-4, 2e-3)
SETTINGS = RunSettings(
    model="Qwen/Qwen2.5-1.5B", model_revision="8faed761d45a263340a0528343f099c05c9a4323"
)
META_INTERVAL = 500
META_SUBSET_SIZE = 500
ACCURACY_INTERVAL = 1000
ACCURACY_SUBSET_SIZE = 128
CONVERGENCE_RATIOS = (0.9, 0.8)


def config_for(spec):
    return dict(SETTINGS.config(spec), counterfactuals=False)


def initialize(directory, prepared, examples):
    config = config_for(RunSpec(RANK, TUNING_SEED, "A-S", 1e-4, GAMMA))
    config.pop("learning_rate")
    config.pop("gamma")
    epoch = math.ceil(len(examples["train"]) / SETTINGS.batch_size)
    plan = freeze(
        directory / "settings.json",
        {
            "config": config,
            "conditions": list(CONDITIONS),
            "confirmation_seeds": list(SEEDS),
            "tuning_seed": TUNING_SEED,
            "gamma": GAMMA,
            "learning_rates": list(LEARNING_RATES),
            "promote_count": 2,
            "epoch_steps": epoch,
            "horizon": epoch * SETTINGS.epochs,
            "data_sha256": prepared["examples_sha256"],
            "datasets": prepared["datasets"],
            "source_sha256": execution_hashes(),
            "versions": runtime_versions(),
            "experiment_sha256": digest(Path(__file__)),
            "lockfile_sha256": digest(Path("uv.lock")),
            "accuracy_steps": accuracy_steps(epoch, SETTINGS.epochs, ACCURACY_INTERVAL),
            "accuracy_subset_size": ACCURACY_SUBSET_SIZE,
            "accuracy_scope": "confirmation",
            "metric_interval": META_INTERVAL,
            "metric_subset_size": META_SUBSET_SIZE,
            "metric_subset_seed": METAMATHQA.seed,
            "convergence_ratios": list(CONVERGENCE_RATIOS),
            "practical_margin_pp": 2,
        },
    )

    record_provenance(directory, __file__)
    return plan


def metadata_for(spec, prepared, plan, directory, selection=None):
    metadata = dict(
        run_metadata(
            config_for(spec), spec.condition, spec.seed, prepared, sources=plan["source_sha256"]
        ),
        experiment_sha256=plan["experiment_sha256"],
        settings_sha256=digest(directory / "settings.json"),
    )
    if selection is not None:
        metadata["selected_lr_sha256"] = digest(selection)
    return metadata


def train_one(
    spec,
    prepared,
    examples,
    plan,
    directory,
    root,
    budget,
    *,
    stop_step=None,
    selection=None,
    device="cuda",
):
    config = config_for(spec)
    metadata = metadata_for(spec, prepared, plan, directory, selection)
    if (root / "training-summary.json").exists() and not (root / "checkpoint.pt").exists():
        raise ValueError(f"training checkpoint missing: {root}")
    model, tokenizer = load_components(config, device)
    config["pad_id"] = tokenizer.pad_token_id
    cache = directory / "data/svd" / SETTINGS.model_revision / str(spec.rank)
    write_json(
        root / "initialization.json",
        attach(model, spec.condition, spec.rank, spec.gamma, spec.seed, cache),
    )
    steps, evaluate = evaluation_callback(
        model,
        tokenizer,
        train_rows=examples["train"],
        metamath_rows=examples["training_development"],
        gsm_rows=examples["development"],
        config=config,
        directory=root,
        budget=budget,
        interval=plan["metric_interval"],
        gsm_accuracy_steps=plan["accuracy_steps"] if selection is not None else (),
        accuracy_subset_size=plan["accuracy_subset_size"],
        subset_size=plan["metric_subset_size"],
        subset_seed=plan["metric_subset_seed"],
        device=device,
    )
    result = train_run(
        model,
        examples["train"],
        spec=spec,
        settings=SETTINGS,
        pad_id=tokenizer.pad_token_id,
        directory=root,
        budget=budget,
        metadata=metadata,
        evaluate=evaluate,
        evaluation_steps=steps,
        stop_step=stop_step,
        device=device,
    )
    if not result.completed:
        raise BudgetExpired(f"{spec.name}: interrupted at step {result.completed_steps}")
    return result


def tune(condition, prepared, examples, plan, directory, next_budget):
    root = directory / "tuning" / condition

    def candidate(lr, target):
        output = candidate_directory(root, lr)
        try:
            train_one(
                RunSpec(RANK, TUNING_SEED, condition, lr, GAMMA),
                prepared,
                examples,
                plan,
                directory,
                output,
                next_budget(),
                stop_step=target,
            )
        except NumericalFailure as error:
            freeze(
                output / "numerical-failure.json",
                {"settings_sha256": digest(directory / "settings.json"), "reason": str(error)},
            )

    selected = tune_condition(
        root,
        condition=condition,
        learning_rates=plan["learning_rates"],
        screen_step=plan["epoch_steps"],
        horizon=plan["horizon"],
        study_sha256=digest(directory / "settings.json"),
        run_candidate=candidate,
        result_path=lambda root, step: metric_path(root, "gsm8k-development", step),
        promote_count=plan["promote_count"],
    )
    print(
        f"{condition}: selected LR={selected['learning_rate']:g}; boundary={selected['boundary']}"
    )
    return selected


def selected_spec(directory, condition, seed):
    selected = read_selection(
        directory / "tuning" / condition, condition, digest(directory / "settings.json")
    )
    return RunSpec(RANK, seed, condition, selected["learning_rate"], GAMMA)


def require_confirmations(directory, plan):
    for condition in plan["conditions"]:
        for seed in plan["confirmation_seeds"]:
            spec = selected_spec(directory, condition, seed)
            root = directory / "confirmation" / spec.name
            if not completed_run(root, plan["horizon"]) or not (root / "checkpoint.pt").exists():
                raise ValueError("all planned confirmation runs must finish before test access")
            record = read_json(root / "run.json")
            if record["selected_lr_sha256"] != digest(
                directory / "tuning" / condition / "selection.json"
            ) or record["settings_sha256"] != digest(directory / "settings.json"):
                raise ValueError("confirmation does not match the frozen learning rate/study")


def test_one(spec, prepared, plan, directory, budget, *, device="cuda"):
    root = directory / "test" / ("BASE" if spec.condition == "BASE" else spec.name)
    selection = (
        None
        if spec.condition == "BASE"
        else directory / "tuning" / spec.condition / "selection.json"
    )
    metadata = metadata_for(spec, prepared, plan, directory, selection)
    model, tokenizer = load_components(config_for(spec), device)
    if spec.condition != "BASE":
        checkpoint = directory / "confirmation" / spec.name / "checkpoint.pt"
        state = load_checkpoint(
            checkpoint, expected_metadata=metadata, expected_steps=plan["horizon"]
        )
        attach(
            model,
            spec.condition,
            spec.rank,
            spec.gamma,
            spec.seed,
            directory / "data/svd" / SETTINGS.model_revision / str(spec.rank),
        )
        load_adapter_state(model, state)
        metadata["checkpoint_sha256"] = digest(checkpoint)
    rows, test_metadata = prepare_test(config_for(spec), directory / "data")
    write_json(root / "test-prepared.json", test_metadata)
    config = dict(config_for(spec), pad_id=tokenizer.pad_token_id)

    def evaluate(model, rows, output, budget):
        return score(model, tokenizer, rows, config, output, budget, device)

    result = evaluate_run(
        model,
        rows,
        evaluate=evaluate,
        directory=root,
        budget=budget,
        metadata=metadata,
    )
    if not result.completed:
        raise BudgetExpired(f"{spec.name}: test evaluation interrupted")


def execute(args, next_budget):
    from dora_spectral.reporting.tuned_math import analyze

    directory = args.directory
    if args.command == "analyze":
        return analyze(directory, read_json(directory / "settings.json"), args.resamples)
    data = directory / "data"
    base_config = config_for(RunSpec(RANK, TUNING_SEED, "A-S", 1e-4, GAMMA))
    if args.command in ("prepare", "run"):
        prepare(base_config, data, METAMATHQA, GSM8K)
    prepared, examples = load_prepared(base_config, data, METAMATHQA, GSM8K)
    plan = initialize(directory, prepared, examples)
    if args.command == "prepare":
        return
    require_gpu()
    if args.command in ("validate", "run"):
        validate_rank(
            directory,
            data,
            plan["config"],
            next_budget,
            prepared_data=(prepared, examples),
            overfit_steps=args.validation_overfit_steps,
        )
    if args.command in ("tune", "confirm", "run"):
        require_validation(directory, plan["config"], plan)
        for condition in args.conditions:
            if args.command in ("tune", "run"):
                tune(condition, prepared, examples, plan, directory, next_budget)
            if args.command in ("confirm", "run"):
                for seed in args.seeds:
                    spec = selected_spec(directory, condition, seed)
                    root = directory / "confirmation" / spec.name
                    if not completed_run(root, plan["horizon"]):
                        train_one(
                            spec,
                            prepared,
                            examples,
                            plan,
                            directory,
                            root,
                            next_budget(),
                            selection=directory / "tuning" / condition / "selection.json",
                        )
    if args.command in ("test", "run"):
        if args.command == "run" and (
            set(args.conditions) != set(CONDITIONS) or set(args.seeds) != set(SEEDS)
        ):
            print("Requested training finished; run test after all planned confirmations complete.")
            return
        require_confirmations(directory, plan)
        for spec in [
            RunSpec(RANK, 0, "BASE", 1e-4, GAMMA),
            *(
                selected_spec(directory, condition, seed)
                for condition in args.conditions
                for seed in args.seeds
            ),
        ]:
            root = directory / "test" / ("BASE" if spec.condition == "BASE" else spec.name)
            if not finished(root):
                test_one(spec, prepared, plan, directory, next_budget())
    if args.command == "run":
        analyze(directory, plan, args.resamples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "validate", "tune", "confirm", "test", "analyze", "run")
    )
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--directory", type=Path, default=Path("outputs/metamathqa"))
    parser.add_argument("--wall-hours", type=float, default=16)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--validation-overfit-steps", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (
        not math.isfinite(args.wall_hours)
        or args.wall_hours <= 0
        or args.resamples < 100
        or args.validation_overfit_steps < 1
        or len(set(args.conditions)) != len(args.conditions)
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("use positive wall hours, >=100 resamples, and distinct conditions/seeds")
    if args.dry_run:
        import json

        print(
            json.dumps(
                {
                    "model": asdict(SETTINGS),
                    "training_data": asdict(METAMATHQA),
                    "evaluation_data": asdict(GSM8K),
                    "rank": RANK,
                    "gamma": GAMMA,
                    "tuning_seed": TUNING_SEED,
                    "learning_rates": LEARNING_RATES,
                    "conditions": args.conditions,
                    "confirmation_seeds": args.seeds,
                    "screening_runs": len(args.conditions) * len(LEARNING_RATES),
                    "promotions": len(args.conditions) * 2,
                    "confirmation_runs": len(args.conditions) * len(args.seeds),
                },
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
