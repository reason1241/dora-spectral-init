"""Run and resume complete study pipelines for one or several ranks on an allocated GPU."""

import argparse
import csv
import fcntl
import importlib.util
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from dora_spectral.workflows import study
from dora_spectral.workflows.config import condition_settings, study_mode, validate_config

ROOT = Path(__file__).resolve().parents[1]
GPU_STAGES = {"pilot", "diagnose", "screen", "promote", "confirm", "test"}
STAGES = (
    "unit-tests",
    "prepare",
    "validate",
    "init",
    "pilot",
    "freeze",
    "diagnose",
    "screen",
    "promote",
    "select",
    "confirm",
    "test",
    "analyze",
)


def pipeline_stages(config):
    stages = list(STAGES)
    if study_mode(config) == "fixed":
        stages = [stage for stage in stages if stage not in ("screen", "promote")]
    active = condition_settings(config)
    if not any({f"E-{suffix}", f"D-{suffix}"}.issubset(active) for suffix in ("S", "R")):
        stages.remove("diagnose")
    return stages


def notification_helpers():
    """Reuse the stage launcher's credential handling without changing frozen package sources."""
    spec = importlib.util.spec_from_file_location(
        "pipeline_notifications", ROOT / "scripts/run_study.py"
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher.TELEGRAM_CONFIG = ROOT / "configs/telegram.local.json"
    return launcher


def failure_context(args):
    for rank in args.ranks or [args.rank]:
        directory = args.directory / f"rank-{rank}" if args.ranks else args.directory
        try:
            state = study.read_json(directory / "pipeline.json")
        except (OSError, ValueError):
            continue
        if not isinstance(state, dict):
            continue
        if state.get("status") != "complete":
            return f"rank-{rank}/{state.get('current_stage') or 'startup'}", directory
    return "pipeline", args.directory


def overfit_failure(directory):
    """Explain a retained failed gate using evaluation NLL, not the last training-batch loss."""
    try:
        record = study.read_json(directory / "validation.json")
        if record.get("gates", {}).get("overfit_and_freeze") is not False:
            return None
        row = record["overfit"]
        criteria = study.read_json(directory / "criteria.json")["criteria"]
        return (
            f"32-example overfit gate failed after {row['steps']} updates: "
            f"initial NLL={row['initial_nll']:.4f}, final NLL={row['final_nll']:.4f}; "
            f"requires final NLL < {criteria['overfit_max_final_nll']:g} and "
            f"< {criteria['overfit_max_final_initial_ratio']:.0%} of initial NLL. "
            "Inspect the retained evidence; a retry with more validation-only updates uses "
            f"--validation-overfit-steps {2 * row['steps']}. Thresholds are unchanged."
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None  # Incomplete evidence must not hide the original worker failure.


def format_duration(seconds):
    hours, remainder = divmod(round(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def write_pipeline_state(path, state):
    study.write_json(path, state)
    report = path.parent / "stage-timings.csv"
    temporary = report.with_suffix(".csv.tmp")
    fields = (
        "stage", "attempt", "status", "started_at", "finished_at", "elapsed_seconds", "elapsed_hms"
    )
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in state.get("stage_timings", []):
            elapsed = row["elapsed_seconds"]
            writer.writerow(
                dict(row, elapsed_hms=format_duration(elapsed) if elapsed is not None else "")
            )
    temporary.replace(report)


def stage_timing(state, stage, status="running"):
    rows = state.setdefault("stage_timings", [])
    now = study.utc_now()
    row = {
        "stage": stage,
        "attempt": 1 + sum(previous["stage"] == stage for previous in rows),
        "status": status,
        "started_at": now,
        "finished_at": now if status == "skipped" else None,
        "elapsed_seconds": 0.0 if status == "skipped" else None,
    }
    rows.append(row)
    return row


def finish_timing(row, began, status):
    row.update(
        status=status,
        finished_at=study.utc_now(),
        elapsed_seconds=round(time.monotonic() - began, 3),
    )


class Allocation:
    def __init__(self, hours):
        self.deadline = time.monotonic() + hours * 3600

    def remaining(self):
        seconds = int(self.deadline - time.monotonic()) - 120
        if seconds <= 240:
            raise RuntimeError("allocation budget reached; rerun the same command to resume")
        return seconds


def run_command(command, seconds):
    """Stream child output; interrupt the whole worker group on stop or deadline."""
    print("[pipeline] " + " ".join(map(str, command)), flush=True)
    with subprocess.Popen(list(map(str, command)), cwd=ROOT, start_new_session=True) as process:
        try:
            code = process.wait(timeout=seconds)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
        if code:
            raise RuntimeError(f"command exited with {code}; inspect output and rerun to resume")


def pipeline(args, run=run_command, budget=None):
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    # Keep the lock inode: removing it would let another process bypass a held lock.
    with (directory / "pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another pipeline is running in {directory}") from error
        execute(args, directory, run, budget)


def execute(args, directory, run, budget=None):
    budget = budget if budget is not None else Allocation(args.wall_hours)
    config = yaml.safe_load(args.config.read_text())
    config["rank"] = args.rank
    validate_config(config)
    data = (args.data or directory / "data").resolve()
    study_dir = directory / "study"
    config_path = directory / "config.yaml"
    state_path = directory / "pipeline.json"
    plan = {
        "config": config,
        "data": str(data),
        "source_sha256": study.sources(),
        "versions": study.versions(),
        "target_hours": args.target_hours,
        "resamples": args.resamples,
    }
    if state_path.exists():
        state = study.read_json(state_path)
        if state["plan"] != plan:
            raise ValueError("pipeline configuration/code/packages changed; use a new --directory")
        if yaml.safe_load(config_path.read_text()) != config:
            raise ValueError("saved pipeline configuration changed")
    else:
        if study_dir.exists() or config_path.exists():
            raise ValueError("directory contains an untracked pipeline; use a new --directory")
        state = {"plan": plan, "completed": [], "validation": None}
        write_pipeline_state(state_path, state)
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    if (study_dir / "study.json").exists():
        manifest = study.read_study(study_dir, check_versions=True)
        if manifest["config"] != config or manifest["data"] != str(data):
            raise ValueError("study differs from pipeline configuration/data")

    # A forced kill has no trustworthy finish time. Retain that gap rather than inventing one.
    for previous in state.get("stage_timings", []):
        if previous["status"] == "running":
            previous["status"] = "interrupted"

    python = sys.executable
    base = [python, ROOT / "scripts/run_study.py", "--directory", study_dir]
    for stage in pipeline_stages(config):
        if stage in state["completed"]:
            continue
        if stage == "unit-tests" and args.skip_unit_tests:
            skipped = state.setdefault("skipped", [])
            if stage not in skipped:
                skipped.append(stage)
                stage_timing(state, stage, "skipped")
            state["updated_at"] = study.utc_now()
            write_pipeline_state(state_path, state)
            print(
                f"[pipeline] Rank {args.rank}: unit tests skipped (--skip-unit-tests)", flush=True
            )
            continue
        began = time.monotonic()
        timing = stage_timing(state, stage)
        state.update(current_stage=stage, status="running", updated_at=study.utc_now())
        write_pipeline_state(state_path, state)
        try:
            seconds = budget.remaining()
            print(
                f"\n[pipeline] Rank {args.rank}: {stage} started at {timing['started_at']} "
                f"({seconds / 3600:.2f} hours left)",
                flush=True,
            )
            if stage == "unit-tests":
                command = [
                    python,
                    "-m",
                    "pytest",
                    "-q",
                    "tests",
                    f"--junitxml={directory / 'unit-tests.xml'}",
                ]
            elif stage == "prepare":
                command = [
                    python,
                    "-m",
                    "dora_spectral.workflows.experiment",
                    "--config",
                    config_path,
                    "prepare",
                    "--data",
                    data,
                ]
            elif stage == "validate":
                # Validation cannot resume in place. Preserve failed attempts and retry fresh.
                validation = Path(state["validation"]) if state["validation"] else None
                passed = (
                    validation
                    and (validation / "validation.json").exists()
                    and study.read_json(validation / "validation.json").get("passed") is True
                )
                if not passed:
                    attempt = 1
                    while (directory / f"validation-{attempt}").exists():
                        attempt += 1
                    validation = directory / f"validation-{attempt}"
                    state["validation"] = str(validation)
                    write_pipeline_state(state_path, state)
                    validation_command = [
                        python,
                        "-m",
                        "dora_spectral.workflows.validation",
                        "--config",
                        config_path,
                        "--data",
                        data,
                        "--directory",
                        validation,
                        "--seconds",
                        str(min(args.validation_seconds, seconds - 60)),
                        "--overfit-steps",
                        str(args.validation_overfit_steps),
                    ]
                    try:
                        run(validation_command, seconds)
                    except RuntimeError as error:
                        detail = overfit_failure(validation)
                        if detail:
                            raise RuntimeError(detail) from error
                        raise
                if study.read_json(validation / "validation.json").get("passed") is not True:
                    raise RuntimeError("GPU validation failed; inspect validation evidence")
                command = None
            elif stage == "init":
                # Initialization may have finished before the pipeline state was saved.
                command = (
                    None
                    if (study_dir / "study.json").exists()
                    else base
                    + [
                        "init",
                        "--config",
                        config_path,
                        "--data",
                        data,
                        "--validation",
                        state["validation"],
                        "--target-hours",
                        str(args.target_hours),
                    ]
                )
            elif stage == "select" and (study_dir / "selection-lock.json").exists():
                # Selection is immutable and cannot be called again after test access.
                study.confirmation_jobs(study_dir, study.read_study(study_dir))
                command = None
            elif stage in GPU_STAGES:
                command = base + [
                    stage,
                    "--wall-hours",
                    str(seconds / 3600),
                    "--job-seconds",
                    str(min(args.job_seconds, seconds - 120)),
                ]
            elif stage == "analyze":
                command = base + [stage, "--resamples", str(args.resamples), "--two-way"]
            else:
                command = base + [stage]
            if command is not None:
                run(command, seconds)
        except BaseException as error:
            finish_timing(timing, began, "stopped")
            state.update(status="stopped", error=str(error), updated_at=study.utc_now())
            write_pipeline_state(state_path, state)
            print(
                f"[pipeline] Rank {args.rank}: {stage} stopped at {timing['finished_at']}; "
                f"wall time {format_duration(timing['elapsed_seconds'])}",
                flush=True,
            )
            raise
        finish_timing(timing, began, "complete")
        state["completed"].append(stage)
        if stage in state.get("skipped", []):
            state["skipped"].remove(stage)
        state.update(status="ready", updated_at=study.utc_now())
        state.pop("error", None)
        write_pipeline_state(state_path, state)
        print(
            f"[pipeline] Rank {args.rank}: {stage} finished at {timing['finished_at']}; "
            f"wall time {format_duration(timing['elapsed_seconds'])}",
            flush=True,
        )
    state.update(status="complete", current_stage=None, updated_at=study.utc_now())
    write_pipeline_state(state_path, state)
    print(
        f"[pipeline] Rank {args.rank} complete. Study: {study_dir}; reports exported to reports/.",
        flush=True,
    )
    print(f"[pipeline] Stage wall-clock timings: {directory / 'stage-timings.csv'}", flush=True)


def rank_sweep(args, run=run_command):
    """Run ranks sequentially with separate evidence and one shared allocation budget."""
    budget = Allocation(args.wall_hours)
    for index, rank in enumerate(args.ranks, 1):
        child = argparse.Namespace(**vars(args))
        child.rank = rank
        child.directory = args.directory / f"rank-{rank}"
        print(f"[pipeline] Rank {index}/{len(args.ranks)}: {rank}", flush=True)
        pipeline(child, run, budget)
    print("[pipeline] All requested ranks complete.", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    ranks = parser.add_mutually_exclusive_group(required=True)
    ranks.add_argument("--rank", type=int, help="run one rank")
    ranks.add_argument("--ranks", type=int, nargs="+", help="run these ranks sequentially")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/experiment.yaml",
        help="recipe to copy, overriding only rank (default: original LR × gamma)",
    )
    parser.add_argument(
        "--directory",
        type=Path,
        help="single rank: runs/rank-N; rank sweep parent: runs/rank-sweep",
    )
    parser.add_argument("--data", type=Path, help="optional compatible prepared-data directory")
    parser.add_argument(
        "--skip-unit-tests",
        action="store_true",
        help="skip CPU tests for every requested rank; GPU validation still runs",
    )
    parser.add_argument(
        "--wall-hours",
        type=float,
        default=16,
        help="total budget for this invocation, below remaining GPU allocation",
    )
    parser.add_argument("--job-seconds", type=int, default=57600)
    parser.add_argument("--validation-seconds", type=int, default=7200)
    parser.add_argument(
        "--validation-overfit-steps",
        type=int,
        default=100,
        help="updates for fresh validation's 32-example overfit probe; thresholds stay unchanged",
    )
    parser.add_argument("--target-hours", type=float, default=100, help="planning estimate only")
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args(argv)
    requested = args.ranks if args.ranks is not None else [args.rank]
    if any(rank <= 0 for rank in requested) or args.resamples <= 0:
        parser.error("ranks and resamples must be positive")
    if len(set(requested)) != len(requested):
        parser.error("ranks must be distinct")
    if any(
        not math.isfinite(value) or value <= 0 for value in (args.wall_hours, args.target_hours)
    ):
        parser.error("wall hours and target hours must be finite and positive")
    if args.job_seconds <= 120 or args.validation_seconds <= 120:
        parser.error("job seconds and validation seconds must exceed 120")
    if args.validation_overfit_steps < 1:
        parser.error("validation overfit steps must be positive")
    args.directory = args.directory or ROOT / "runs" / (
        "rank-sweep" if args.ranks is not None else f"rank-{args.rank}"
    )
    return args


def main():
    args = parse_args()
    launcher = notification_helpers()
    settings = launcher.telegram_settings()
    began = time.monotonic()

    def stop(signum, frame):
        raise KeyboardInterrupt("termination requested; rerun the same command to resume")

    signal.signal(signal.SIGTERM, stop)
    try:
        if args.ranks is not None:
            rank_sweep(args)
        else:
            pipeline(args)
    except (Exception, KeyboardInterrupt) as error:
        print(f"[pipeline] Stopped: {error}", file=sys.stderr, flush=True)
        if settings:
            try:
                launcher.notify_stage(
                    settings,
                    failure_context(args),
                    "stopped",
                    time.monotonic() - began,
                    f"Reason: {type(error).__name__}. "
                    "Inspect pipeline.json and the console output.",
                )
            except Exception:
                print("[telegram] Pipeline alert failed; pipeline exit unchanged.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
