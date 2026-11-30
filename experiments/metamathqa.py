"""Tune and confirm spectral/random LoRA and DoRA on MetaMathQA, evaluating on GSM8K."""

import argparse
import math
from dataclasses import asdict, replace
from pathlib import Path

from dora_spectral.adapters.model import attach
from dora_spectral.common.io import read_json, write_json
from dora_spectral.data.datasets import GSM8K, METAMATHQA, load_prepared, prepare, prepare_test
from dora_spectral.evaluation import evaluate_run
from dora_spectral.execution import session
from dora_spectral.measurements import evaluation_callback, metric_path
from dora_spectral.measurements.gsm8k import score
from dora_spectral.measurements.metamathqa import accuracy_steps, measurement_plan
from dora_spectral.models import load_components, require_gpu
from dora_spectral.notifications import stage_alerts
from dora_spectral.reporting.results import finished
from dora_spectral.runs import RunSettings, RunSpec
from dora_spectral.tracking import record_environment, run_metadata
from dora_spectral.training import (
    BudgetExpired,
    NumericalFailure,
    latest_checkpoint,
    load_checkpoint,
    train,
)
from dora_spectral.tuning import (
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
    model="Qwen/Qwen2.5-1.5B",
    model_revision="8faed761d45a263340a0528343f099c05c9a4323",
    microbatch_size=8,
)
LEARNING_RATE_SOURCES_7B = [
    "reports/ssamudrala34/metamathqa-suraj-as-ar",
    "reports/bshook9/metamathqa-v4",
    "reports/mchoi345/metamathqa-es-er-mb8",
    "reports/mchoi345/metamathqa-baselines-mb8-h100",
]
# Match the selected 1.5B rates for the first-epoch comparison.
LEARNING_RATES_7B = {
    "A-S": 2e-5,
    "A-R": 1e-5,
    "D-S": 1e-5,
    "D-R": 2e-5,
    "E-S": 1e-5,
    "E-R": 2e-5,
    "L0": 2e-5,
    "D0": 2e-4,
}
MODEL_PRESETS = {
    "1.5b": {},
    "7b": {
        "model_overrides": {
            "model": "Qwen/Qwen2.5-7B",
            "model_revision": "d149729398750b98c0af14eb82c78cfe92750796",
            "microbatch_size": 2,
        },
        "default_stop_after_epochs": 1,
        "default_seeds": (606,),
        "default_directory": "outputs/metamathqa-7b",
        "fixed_rate_plan": {
            "fixed_learning_rates": LEARNING_RATES_7B,
            "learning_rate_sources": LEARNING_RATE_SOURCES_7B,
        },
    },
}
META_INTERVAL = 500
META_SUBSET_SIZE = 500
ACCURACY_INTERVAL = 1000
ACCURACY_SUBSET_SIZE = 128
CONVERGENCE_RATIOS = (0.9, 0.8)


def settings_for(model_size):
    return replace(SETTINGS, **MODEL_PRESETS[model_size].get("model_overrides", {}))


def initialize(directory, prepared, examples, *, model_size="1.5b", stop_after_epochs=None):
    settings = settings_for(model_size)
    preset = MODEL_PRESETS[model_size]
    # The trainer uses config['epochs'] to schedule learning rates.
    measured_epochs = stop_after_epochs
    if measured_epochs is None:
        measured_epochs = preset.get("default_stop_after_epochs", settings.epochs)
    if not 1 <= measured_epochs <= settings.epochs:
        raise ValueError(f"stop_after_epochs must be between 1 and {settings.epochs}")
    config = settings.config(RunSpec(RANK, TUNING_SEED, "A-S", 1e-4, GAMMA))
    config.pop("learning_rate")
    config.pop("gamma")
    epoch = math.ceil(len(examples["train"]) / settings.batch_size)
    learning_rates = preset.get(
        "fixed_rate_plan", {"learning_rates": list(LEARNING_RATES), "promote_count": 2}
    )
    plan = freeze(
        directory / "settings.json",
        {
            "schema_version": 4,
            "experiment": "metamathqa",
            "config": config,
            "conditions": list(learning_rates.get("fixed_learning_rates", CONDITIONS)),
            "confirmation_seeds": list(SEEDS),
            "tuning_seed": TUNING_SEED,
            "gamma": GAMMA,
            **learning_rates,
            "epoch_steps": epoch,
            "horizon": epoch * measured_epochs,
            "data_sha256": prepared["examples_sha256"],
            "datasets": prepared["datasets"],
            "accuracy_steps": accuracy_steps(epoch, measured_epochs, ACCURACY_INTERVAL),
            "accuracy_subset_size": ACCURACY_SUBSET_SIZE,
            "accuracy_scope": "confirmation",
            "metric_interval": META_INTERVAL,
            "metric_subset_size": META_SUBSET_SIZE,
            "metric_subset_seed": METAMATHQA.seed,
            "convergence_ratios": list(CONVERGENCE_RATIOS),
            "practical_margin_pp": 2,
            # Confirmation adapter weights kept for offline weight-movement analysis.
            "snapshot_steps": [epoch * n for n in range(1, measured_epochs + 1)],
            "test_count": 1319,
            "measurement_plans": {
                role: measurement_plan(
                    epoch,
                    measured_epochs,
                    examples["training_development"],
                    examples["development"],
                    confirmation=role == "confirmation",
                    interval=META_INTERVAL,
                    subset_size=META_SUBSET_SIZE,
                    subset_seed=METAMATHQA.seed,
                    accuracy_interval=ACCURACY_INTERVAL,
                    accuracy_subset_size=ACCURACY_SUBSET_SIZE,
                )
                for role in ("tuning", "confirmation")
            },
        },
    )

    record_environment(directory)
    return plan


def run_config(spec, plan):
    return dict(plan["config"], rank=spec.rank, learning_rate=spec.learning_rate, gamma=spec.gamma)


def selection_path(spec, directory, plan):
    if spec.condition == "BASE" or "fixed_learning_rates" in plan:
        return None
    return directory / "tuning" / spec.condition / "selection.json"


def metadata_for(spec, prepared, directory, plan, selection=None):
    metadata = dict(
        run_metadata(run_config(spec, plan), spec.condition, spec.seed, prepared),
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
    config = run_config(spec, plan)
    metadata = metadata_for(spec, prepared, directory, plan, selection)
    confirmation = selection is not None or "fixed_learning_rates" in plan
    measurements = plan["measurement_plans"]["confirmation" if confirmation else "tuning"]
    metadata["measurement_plan"] = measurements
    if (root / "training-summary.json").exists() and latest_checkpoint(root) is None:
        raise ValueError(f"training checkpoint missing: {root}")
    model, tokenizer = load_components(config, device)
    config["pad_id"] = tokenizer.pad_token_id
    cache = directory / "data/svd" / config["model_revision"] / str(spec.rank)
    model, audit = attach(model, spec.condition, spec.rank, spec.gamma, spec.seed, cache)
    write_json(root / "initialization.json", audit)
    steps, evaluate = evaluation_callback(
        model,
        tokenizer,
        datasets={"metamathqa": examples["training_development"], "gsm8k": examples["development"]},
        plan=measurements,
        config=config,
        directory=root,
        budget=budget,
        device=device,
    )
    return train(
        model,
        examples["train"],
        config,
        spec.seed,
        plan["horizon"] if stop_step is None else stop_step,
        root,
        budget,
        metadata,
        device,
        evaluation_steps=steps,
        evaluate=evaluate,
        tokenizer=tokenizer,
        snapshot_steps=plan["snapshot_steps"] if confirmation else (),
    )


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
    fixed_rates = read_json(directory / "settings.json").get("fixed_learning_rates")
    if fixed_rates is not None:
        return RunSpec(RANK, seed, condition, fixed_rates[condition], GAMMA)
    selected = read_selection(
        directory / "tuning" / condition, condition, digest(directory / "settings.json")
    )
    return RunSpec(RANK, seed, condition, selected["learning_rate"], GAMMA)


def confirmation_checkpoint(spec, prepared, plan, directory):
    """Require this run's completed checkpoint and locked LR before official test access."""
    selection = selection_path(spec, directory, plan)
    selected = selected_spec(directory, spec.condition, spec.seed)
    if selected != spec:
        raise ValueError("confirmation specification differs from the locked learning rate")
    root = directory / "confirmation" / spec.name
    checkpoint = latest_checkpoint(root)
    if not completed_run(root, plan["horizon"]) or checkpoint is None:
        raise ValueError(f"completed confirmation checkpoint required: {root}")
    metadata = metadata_for(spec, prepared, directory, plan, selection)
    metadata["measurement_plan"] = plan["measurement_plans"]["confirmation"]
    if read_json(root / "run.json") != metadata:
        raise ValueError("confirmation does not match the frozen learning rate/study")
    return checkpoint, metadata


def test_one(spec, prepared, plan, directory, budget, *, device="cuda"):
    root = directory / "test" / ("BASE" if spec.condition == "BASE" else spec.name)
    selection = selection_path(spec, directory, plan)
    checkpoint = None
    metadata = metadata_for(spec, prepared, directory, plan, selection)
    config = run_config(spec, plan)
    if spec.condition != "BASE":
        checkpoint, metadata = confirmation_checkpoint(spec, prepared, plan, directory)
    model, tokenizer = load_components(config, device)
    if spec.condition != "BASE":
        model, _ = attach(
            model,
            spec.condition,
            spec.rank,
            spec.gamma,
            spec.seed,
            directory / "data/svd" / config["model_revision"] / str(spec.rank),
        )
        load_checkpoint(
            checkpoint, model, expected_metadata=metadata, expected_steps=plan["horizon"]
        )
    rows, test_metadata = prepare_test(config, directory / "data")
    write_json(root / "test-prepared.json", test_metadata)
    config["pad_id"] = tokenizer.pad_token_id

    def evaluate(model, rows, output, budget):
        return score(model, tokenizer, rows, config, output, budget, device)

    return evaluate_run(
        model,
        rows,
        evaluate=evaluate,
        directory=root,
        budget=budget,
        metadata=metadata,
    )


def execute(args, next_budget):
    from dora_spectral.reporting.report import analyze

    directory = args.directory
    if args.command == "analyze":
        return analyze(directory, read_json(directory / "settings.json"), args.resamples)
    model_size = getattr(args, "model_size", "1.5b")
    data = directory / "data"
    base_config = settings_for(model_size).config(RunSpec(RANK, TUNING_SEED, "A-S", 1e-4, GAMMA))
    if args.command in ("prepare", "run"):
        prepare(base_config, data, METAMATHQA, GSM8K)
    prepared, examples = load_prepared(base_config, data, METAMATHQA, GSM8K)
    plan = initialize(
        directory,
        prepared,
        examples,
        model_size=model_size,
        stop_after_epochs=getattr(args, "stop_after_epochs", None),
    )
    if args.command == "prepare":
        return
    require_gpu()
    if args.command in ("tune", "confirm", "run"):
        for condition in args.conditions:
            if args.command in ("tune", "run") and "fixed_learning_rates" not in plan:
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
                            selection=selection_path(spec, directory, plan),
                        )
    if args.command in ("test", "run"):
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
    if (
        args.command == "run"
        and set(args.conditions) == set(CONDITIONS)
        and set(args.seeds) == set(SEEDS)
    ):
        analyze(directory, plan, args.resamples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "tune", "confirm", "test", "analyze", "run"))
    parser.add_argument("--model-size", choices=MODEL_PRESETS, default="1.5b")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument(
        "--stop-after-epochs",
        type=int,
        choices=range(1, SETTINGS.epochs + 1),
        help="last epoch to train while keeping the full cosine schedule",
    )
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--wall-hours", type=float, default=16)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    preset = MODEL_PRESETS[args.model_size]
    args.stop_after_epochs = args.stop_after_epochs or preset.get("default_stop_after_epochs")
    args.seeds = args.seeds or list(preset.get("default_seeds", SEEDS))
    args.directory = args.directory or Path(preset.get("default_directory", "outputs/metamathqa"))
    fixed_rate_plan = preset.get("fixed_rate_plan", {})
    if fixed_rate_plan and args.command == "tune":
        parser.error("this comparison uses fixed learning rates. Use confirm or run.")
    if (
        not math.isfinite(args.wall_hours)
        or args.wall_hours <= 0
        or args.resamples < 100
        or len(set(args.conditions)) != len(args.conditions)
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("use positive wall hours, >=100 resamples, and distinct conditions/seeds")
    if args.dry_run:
        import json

        tuning_conditions = 0 if fixed_rate_plan else len(args.conditions)
        print(
            json.dumps(
                {
                    "model": asdict(settings_for(args.model_size)),
                    **(
                        {"stop_after_epochs": args.stop_after_epochs}
                        if args.stop_after_epochs is not None
                        else {}
                    ),
                    **(
                        {"learning_rate_sources": fixed_rate_plan["learning_rate_sources"]}
                        if fixed_rate_plan
                        else {}
                    ),
                    "training_data": asdict(METAMATHQA),
                    "evaluation_data": asdict(GSM8K),
                    "rank": RANK,
                    "gamma": GAMMA,
                    "tuning_seed": TUNING_SEED,
                    "learning_rates": fixed_rate_plan.get("fixed_learning_rates", LEARNING_RATES),
                    "conditions": args.conditions,
                    "confirmation_seeds": args.seeds,
                    "screening_runs": tuning_conditions * len(LEARNING_RATES),
                    "promotions": tuning_conditions * 2,
                    "confirmation_runs": len(args.conditions) * len(args.seeds),
                },
                indent=2,
            )
        )
        return 0
    with stage_alerts(f"metamathqa {args.command} ({args.directory.name})") as stage:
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
