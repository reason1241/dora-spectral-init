"""Plot cumulative confirmation time minus development generation for MetaMathQA."""

import argparse
import json
import math
from itertools import accumulate, pairwise
from pathlib import Path

from dora_spectral.common.conditions import DEFAULT_CONDITIONS
from dora_spectral.common.io import read_json

REFERENCE_SEED = 606
RUNS_PER_CONDITION = 4


class IncompleteTimingError(ValueError):
    """The saved timing does not cover one continuous confirmation run."""


def subtract_generation_time(run, elapsed_seconds):
    """Remove timed development generation after each logged optimizer step."""
    plan = read_json(run / "run.json")["measurement_plan"]
    generation = [0.0] * len(elapsed_seconds)
    for name, descriptor in plan.items():
        if "accuracy" not in descriptor["metrics"]:
            continue
        for step in descriptor["steps"]:
            if step == len(elapsed_seconds):
                continue  # This evaluation runs after the last plotted optimizer step.
            path = run / "measurements" / name / f"step-{step}" / "metrics.json"
            record = read_json(path)
            if not 0 <= step < len(generation) or record["step"] != step:
                raise ValueError(f"unexpected generation step: {path}")
            if record.get("reused_from"):
                continue
            seconds = record.get("seconds")
            if seconds is None or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"missing or invalid generation duration: {path}")
            generation[step] += seconds

    # Each timestamp includes generation scheduled after the preceding optimizer step.
    return [
        elapsed - generated
        for elapsed, generated in zip(elapsed_seconds, accumulate(generation), strict=True)
    ]


def read_elapsed_curve(path, horizon):
    """Return adjusted elapsed time at each recorded optimizer step."""
    state = read_json(path)
    summary = read_json(path.with_name("training-summary.json"))
    attempts = [
        json.loads(line) for line in path.with_name("invocations.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if len(attempts) != 1 or attempts[0]["status"] != "complete":
        raise IncompleteTimingError(f"need one completed invocation: {path.parent}")
    if state["global_step"] != horizon or summary["completed_steps"] != horizon:
        raise IncompleteTimingError(f"confirmation did not reach step {horizon}: {path.parent}")

    steps, seconds = [], []
    for row in state["log_history"]:
        if "learning_rate" in row and "train_runtime" in row:
            steps.append(row["step"])
            seconds.append(row["train_runtime"])
    if steps != list(range(1, horizon + 1)):
        raise IncompleteTimingError(f"need elapsed time at every optimizer step: {path}")
    if any(value is None or not math.isfinite(value) or value < 0 for value in seconds) or any(
        earlier > later for earlier, later in pairwise(seconds)
    ):
        raise IncompleteTimingError(f"elapsed timer is invalid or reset: {path}")
    seconds = subtract_generation_time(path.parent, seconds)
    if seconds[0] < 0 or any(earlier > later for earlier, later in pairwise(seconds)):
        raise ValueError(f"generation duration exceeds the recorded elapsed time: {path}")
    return steps, [value / 3600 for value in seconds], attempts[0]["device_name"]


def load_elapsed_curves(directory, seed=None):
    """Select four continuous runs per condition, or one explicit matched seed."""
    available = {condition: {} for condition in DEFAULT_CONDITIONS}
    settings = None
    seed_pattern = "*" if seed is None else str(seed)
    for path in sorted(directory.rglob(f"confirmation/*-s{seed_pattern}/trainer_state.json")):
        condition, _, seed_text = path.parent.name.rpartition("-s")
        settings_path = path.parents[2] / "settings.json"
        if condition not in available or not seed_text.isdecimal() or not settings_path.is_file():
            continue
        plan = read_json(settings_path)
        if plan.get("experiment") != "metamathqa":
            continue
        if settings is not None and plan != settings:
            raise ValueError(f"MetaMathQA experiment settings differ: {settings_path}")
        try:
            curve = read_elapsed_curve(path, plan["horizon"])
        except (IncompleteTimingError, FileNotFoundError):
            if seed is not None:
                raise
            continue
        run_seed = int(seed_text)
        if run_seed in available[condition]:
            raise ValueError(f"duplicate {condition} run for seed {run_seed}: {path.parent}")
        settings = plan
        available[condition][run_seed] = curve

    required = 1 if seed is not None else RUNS_PER_CONDITION
    curves, selected, devices = {}, {}, set()
    for condition, runs in sorted(available.items()):
        if len(runs) < required:
            raise ValueError(
                f"{condition} has {len(runs)} continuous runs, expected at least {required}"
            )
        # Keep the previously inspected seed and fill the remaining slots by seed ID.
        seeds = sorted(runs, key=lambda value: (value != REFERENCE_SEED, value))[:required]
        selected[condition] = sorted(seeds)
        steps = runs[seeds[0]][0]
        curves[condition] = (steps, [runs[value][1] for value in seeds])
        devices.update(runs[value][2] for value in seeds)
    if len(devices) != 1:
        raise ValueError(f"GPU differs across selected runs: {', '.join(sorted(devices))}")
    return curves, selected


def plot_elapsed_time(curves, output):
    """Plot adjusted cumulative elapsed time against completed optimizer updates."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for condition, (steps, hours) in curves.items():
        mean = np.mean(hours, axis=0)
        (line,) = axis.plot(steps, mean, label=condition)
        if len(hours) > 1:
            sd = np.std(hours, axis=0, ddof=1)
            axis.fill_between(steps, mean - sd, mean + sd, color=line.get_color(), alpha=0.15)
    axis.set(xlabel="Optimizer steps", ylabel="Elapsed time minus dev generation (hours)")
    axis.set_xlim(left=0)
    axis.set_ylim(bottom=0)
    axis.legend(loc="upper left", ncol=4, fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, facecolor="white")
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("results/metamathqa"),
                        help="MetaMathQA experiment directory or a tree of team exports")
    parser.add_argument("--seed", type=int, help="plot a single matched seed instead")
    parser.add_argument("--output", type=Path, help="destination PNG")
    args = parser.parse_args(argv)
    prefix = "four-seed" if args.seed is None else f"seed-{args.seed}"
    output = args.output or Path(
        f"outputs/figures/{prefix}-elapsed-time-by-step-without-dev-generation.png"
    )
    try:
        curves, selected = load_elapsed_curves(args.directory, args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    plot_elapsed_time(curves, output)
    for condition, seeds in selected.items():
        print(f"{condition}: {', '.join(map(str, seeds))}")
    print(output)


if __name__ == "__main__":
    main()
