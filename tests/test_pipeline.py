import csv
import fcntl
import importlib.util
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

SPEC = importlib.util.spec_from_file_location(
    "rank_pipeline", Path(__file__).parents[1] / "scripts/run_pipeline.py"
)
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.study, "versions", lambda: {"torch": "test"})
    args = pipeline.parse_args(["--rank", "8", "--directory", str(tmp_path / "rank-8")])
    calls = []

    def run(command, seconds):
        command = list(map(str, command))
        assert seconds > 240
        if "pytest" in command:
            stage = "unit-tests"
        elif "dora_spectral.workflows.validation" in command:
            stage = "validate"
            validation = Path(command[command.index("--directory") + 1])
            pipeline.study.write_json(validation / "validation.json", {"passed": True})
        elif "prepare" in command:
            stage = "prepare"
        else:
            stage = command[4]
            if stage == "init":
                config = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())
                study_dir = Path(command[command.index("--directory") + 1])
                data = command[command.index("--data") + 1]
                pipeline.study.write_json(
                    study_dir / "study.json",
                    {
                        "config": config,
                        "data": data,
                        "source_sha256": pipeline.study.sources(),
                        "versions": pipeline.study.versions(),
                    },
                )
                pipeline.study.write_json(study_dir / "config.json", config)
                (study_dir / "config.yaml").write_text(yaml.safe_dump(config))
        calls.append(stage)

    return args, calls, run


def test_all_stages_and_completed_restart(setup):
    args, calls, run = setup
    pipeline.pipeline(args, run)
    assert calls == list(pipeline.STAGES)
    assert yaml.safe_load((args.directory / "config.yaml").read_text())["rank"] == 8
    state = pipeline.study.read_json(args.directory / "pipeline.json")
    assert state["status"] == "complete"
    pipeline.pipeline(args, run)
    assert calls == list(pipeline.STAGES)


def test_skipped_tests_are_recorded_separately_and_can_run_on_restart(setup):
    args, calls, run = setup
    args.skip_unit_tests = True
    pipeline.pipeline(args, run)
    expected = [stage for stage in pipeline.STAGES if stage != "unit-tests"]
    assert calls == expected
    state = pipeline.study.read_json(args.directory / "pipeline.json")
    assert state["status"] == "complete"
    assert state["completed"] == expected
    assert state["skipped"] == ["unit-tests"]
    assert "skip_unit_tests" not in state["plan"]
    assert "skip_unit_tests" not in state["plan"]["config"]
    plan = state["plan"]
    calls.clear()
    pipeline.pipeline(args, run)
    assert calls == []

    args.skip_unit_tests = False
    pipeline.pipeline(args, run)
    assert calls == ["unit-tests"]
    state = pipeline.study.read_json(args.directory / "pipeline.json")
    assert "unit-tests" in state["completed"]
    assert state["skipped"] == []
    assert state["plan"] == plan


@pytest.mark.parametrize("failed_stage", ["unit-tests", "validate"])
def test_skip_tests_can_be_enabled_when_resuming_existing_pipeline(setup, failed_stage):
    args, calls, run = setup

    def fail(command, seconds):
        if (failed_stage == "unit-tests" and "pytest" in command) or (
            failed_stage == "validate" and "dora_spectral.workflows.validation" in command
        ):
            raise RuntimeError("worker failed")
        run(command, seconds)

    with pytest.raises(RuntimeError, match="worker failed"):
        pipeline.pipeline(args, fail)
    plan = pipeline.study.read_json(args.directory / "pipeline.json")["plan"]
    calls.clear()
    args.skip_unit_tests = True
    pipeline.pipeline(args, run)
    assert "unit-tests" not in calls
    assert "validate" in calls
    state = pipeline.study.read_json(args.directory / "pipeline.json")
    assert state["status"] == "complete"
    assert state["plan"] == plan
    if failed_stage == "unit-tests":
        assert "unit-tests" not in state["completed"]
        assert state["skipped"] == ["unit-tests"]


def test_wall_clock_timings_cover_cpu_and_gpu_stages_and_are_not_repeated(
    setup, monkeypatch, capsys
):
    args, calls, run = setup
    now = [0]
    origin = datetime(2026, 11, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        pipeline.study, "utc_now", lambda: (origin + timedelta(seconds=now[0])).isoformat()
    )
    durations = {"unit-tests": 3, "prepare": 7, "validate": 13}

    def timed(command, seconds):
        run(command, seconds)
        now[0] += durations.get(calls[-1], 2)

    pipeline.pipeline(args, timed)
    records = pipeline.study.read_json(args.directory / "pipeline.json")["stage_timings"]
    assert [row["stage"] for row in records] == list(pipeline.STAGES)
    for row in records:
        assert row["status"] == "complete"
        assert row["attempt"] == 1
        expected = durations.get(row["stage"], 2)
        assert row["elapsed_seconds"] == expected
        elapsed = datetime.fromisoformat(row["finished_at"]) - datetime.fromisoformat(
            row["started_at"]
        )
        assert elapsed.total_seconds() == expected
    with (args.directory / "stage-timings.csv").open(newline="") as stream:
        report = list(csv.DictReader(stream))
    assert len(report) == len(pipeline.STAGES)
    assert report[0]["elapsed_hms"] == "00:00:03"
    assert report[2]["elapsed_hms"] == "00:00:13"
    assert report[0]["started_at"].endswith("+00:00")
    output = capsys.readouterr().out
    assert "unit-tests finished at" in output
    assert "wall time 00:00:13" in output

    calls.clear()
    pipeline.pipeline(args, timed)
    assert calls == []
    assert pipeline.study.read_json(args.directory / "pipeline.json")["stage_timings"] == records


@pytest.mark.parametrize(
    "error",
    [RuntimeError("worker failed"), KeyboardInterrupt(), subprocess.TimeoutExpired("v", 31)],
)
def test_failed_and_resumed_attempts_keep_separate_wall_clock_timings(setup, monkeypatch, error):
    args, calls, run = setup
    now = [0]
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: now[0])

    def fail(command, seconds):
        if "dora_spectral.workflows.validation" in command:
            now[0] += 31
            raise error
        run(command, seconds)
        now[0] += 1

    with pytest.raises(type(error)):
        pipeline.pipeline(args, fail)
    state = pipeline.study.read_json(args.directory / "pipeline.json")
    failed = state["stage_timings"][-1].copy()
    assert failed["stage"] == "validate"
    assert failed["status"] == "stopped"
    assert failed["elapsed_seconds"] == 31
    assert failed["finished_at"] is not None

    def retry(command, seconds):
        run(command, seconds)
        now[0] += 5

    pipeline.pipeline(args, retry)
    attempts = [
        row for row in pipeline.study.read_json(args.directory / "pipeline.json")["stage_timings"]
        if row["stage"] == "validate"
    ]
    assert attempts[0] == failed
    assert attempts[1]["attempt"] == 2
    assert attempts[1]["status"] == "complete"
    assert attempts[1]["elapsed_seconds"] == 5


def test_resume_preserves_unknown_duration_after_forced_kill(setup):
    args, calls, run = setup

    def fail(command, seconds):
        if "dora_spectral.workflows.validation" in command:
            raise RuntimeError("worker failed")
        run(command, seconds)

    with pytest.raises(RuntimeError):
        pipeline.pipeline(args, fail)
    state_path = args.directory / "pipeline.json"
    state = pipeline.study.read_json(state_path)
    state["stage_timings"][-1].update(
        status="running", finished_at=None, elapsed_seconds=None
    )
    pipeline.study.write_json(state_path, state)
    pipeline.pipeline(args, run)
    attempts = [
        row for row in pipeline.study.read_json(state_path)["stage_timings"]
        if row["stage"] == "validate"
    ]
    assert len(attempts) == 2
    assert attempts[0]["status"] == "interrupted"
    assert attempts[0]["finished_at"] is None
    assert attempts[0]["elapsed_seconds"] is None
    assert attempts[1]["status"] == "complete"


def test_failure_blocks_later_stages_and_resumes_same_stage(setup):
    args, calls, run = setup

    def fail(command, seconds):
        if "screen" in command:
            raise RuntimeError("worker failed")
        run(command, seconds)

    with pytest.raises(RuntimeError, match="worker failed"):
        pipeline.pipeline(args, fail)
    state = pipeline.study.read_json(args.directory / "pipeline.json")
    assert state["status"] == "stopped"
    assert state["current_stage"] == "screen"
    assert "confirm" not in calls and "test" not in calls
    calls.clear()
    pipeline.pipeline(args, run)
    assert calls == list(pipeline.STAGES[pipeline.STAGES.index("screen") :])


def test_validation_failure_preserves_evidence_and_retries_fresh(setup):
    args, calls, run = setup

    def fail(command, seconds):
        if "dora_spectral.workflows.validation" in command:
            path = Path(command[command.index("--directory") + 1])
            pipeline.study.write_json(path / "validation.json", {"passed": False})
            raise RuntimeError("validation failed")
        run(command, seconds)

    with pytest.raises(RuntimeError, match="validation failed"):
        pipeline.pipeline(args, fail)
    assert calls == ["unit-tests", "prepare"]
    pipeline.pipeline(args, run)
    state = pipeline.study.read_json(args.directory / "pipeline.json")
    assert Path(state["validation"]).name == "validation-2"
    assert pipeline.study.read_json(args.directory / "validation-1/validation.json") == {
        "passed": False
    }


@pytest.mark.parametrize("skip_unit_tests", [False, True])
def test_validation_must_pass_even_if_command_exits_successfully(setup, skip_unit_tests):
    args, calls, run = setup
    args.skip_unit_tests = skip_unit_tests

    def false_success(command, seconds):
        run(command, seconds)
        if "dora_spectral.workflows.validation" in command:
            path = Path(command[command.index("--directory") + 1])
            pipeline.study.write_json(path / "validation.json", {"passed": False})

    with pytest.raises(RuntimeError, match="GPU validation failed"):
        pipeline.pipeline(args, false_success)
    assert "init" not in calls


def test_reject_changed_rank_recipe_or_sources(setup, monkeypatch):
    args, calls, run = setup
    pipeline.pipeline(args, run)
    args.rank = 32
    with pytest.raises(ValueError, match="changed"):
        pipeline.pipeline(args, run)
    args.rank = 8
    monkeypatch.setattr(pipeline.study, "sources", lambda: {"changed": "source"})
    with pytest.raises(ValueError, match="changed"):
        pipeline.pipeline(args, run)


def test_existing_lock_blocks_duplicate_pipeline(setup):
    args, calls, run = setup
    args.directory.mkdir()
    with (args.directory / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="another pipeline"):
            pipeline.pipeline(args, run)
    assert calls == []


def test_allocation_is_shared_across_stages(setup, monkeypatch):
    args, calls, run = setup
    now = [0]
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: now[0])
    args.wall_hours = 1

    def slow(command, seconds):
        run(command, seconds)
        now[0] += 3300

    with pytest.raises(RuntimeError, match="allocation budget"):
        pipeline.pipeline(args, slow)
    assert calls == ["unit-tests"]
    assert pipeline.study.read_json(args.directory / "pipeline.json")["status"] == "stopped"


def test_reuse_validation_that_finished_before_state_was_saved(setup):
    args, calls, run = setup

    def interrupt_after_validation(command, seconds):
        run(command, seconds)
        if "dora_spectral.workflows.validation" in command:
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        pipeline.pipeline(args, interrupt_after_validation)
    calls.clear()
    pipeline.pipeline(args, run)
    assert "validate" not in calls
    assert not (args.directory / "validation-2").exists()
    assert calls[0] == "init"


def test_child_failure_is_not_success():
    with pytest.raises(RuntimeError, match="exited with 7"):
        pipeline.run_command([sys.executable, "-c", "raise SystemExit(7)"], 5)


def test_child_deadline_interrupts_and_reaps_worker():
    with pytest.raises(subprocess.TimeoutExpired):
        pipeline.run_command([sys.executable, "-c", "import time; time.sleep(30)"], 0.1)


@pytest.mark.parametrize("skip_unit_tests", [False, True])
def test_rank_sweep_runs_sequentially_with_isolated_configs_and_resumes(setup, skip_unit_tests):
    args, calls, run = setup
    args.ranks = [8, 16, 32]
    args.skip_unit_tests = skip_unit_tests
    args.config = pipeline.ROOT / "configs/rank_sensitivity.yaml"
    pipeline.rank_sweep(args, run)
    expected = [
        stage for stage in pipeline.STAGES if stage not in {"screen", "promote", "diagnose"}
    ]
    if skip_unit_tests:
        expected.remove("unit-tests")
    assert calls == expected * 3
    for rank in args.ranks:
        state = pipeline.study.read_json(args.directory / f"rank-{rank}/pipeline.json")
        assert state["status"] == "complete"
        assert state["plan"]["config"]["rank"] == rank
        assert state["plan"]["config"]["search"]["learning_rates"] == [0.0001]
        if skip_unit_tests:
            assert state["skipped"] == ["unit-tests"]
            assert "unit-tests" not in state["completed"]
    calls.clear()
    pipeline.rank_sweep(args, run)
    assert calls == []


def test_sweep_stops_at_failed_rank_and_resumes_without_repeating_finished_ranks(setup):
    args, calls, run = setup
    args.ranks = [8, 16, 32]

    def fail(command, seconds):
        if "screen" in command and args.directory / "rank-16/study" in command:
            raise RuntimeError("rank 16 worker failed")
        run(command, seconds)

    with pytest.raises(RuntimeError, match="rank 16 worker failed"):
        pipeline.rank_sweep(args, fail)
    assert not (args.directory / "rank-32").exists()
    calls.clear()
    pipeline.rank_sweep(args, run)
    assert calls == list(pipeline.STAGES[pipeline.STAGES.index("screen") :]) + list(pipeline.STAGES)


def test_sweep_shares_one_time_budget_across_ranks(setup, monkeypatch):
    args, calls, run = setup
    args.ranks = [8, 16]
    args.wall_hours = 1
    now = [0]
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: now[0])

    def slow(command, seconds):
        run(command, seconds)
        if "analyze" in command:
            now[0] = 3300

    with pytest.raises(RuntimeError, match="allocation budget"):
        pipeline.rank_sweep(args, slow)
    assert calls == list(pipeline.STAGES)
    state = pipeline.study.read_json(args.directory / "rank-16/pipeline.json")
    assert state["status"] == "stopped"
    assert state["completed"] == []


def test_sweep_cli_and_single_rank_defaults():
    args = pipeline.parse_args(["--ranks", "8", "16", "32"])
    assert args.rank is None
    assert args.ranks == [8, 16, 32]
    assert args.directory == pipeline.ROOT / "runs/rank-sweep"
    single = pipeline.parse_args(["--rank", "8"])
    assert single.ranks is None
    assert single.directory == pipeline.ROOT / "runs/rank-8"
    assert single.skip_unit_tests is False
    assert pipeline.parse_args(["--ranks", "4", "8", "--skip-unit-tests"]).skip_unit_tests is True


def write_overfit_failure(directory, steps):
    pipeline.study.write_json(
        directory / "validation.json",
        {
            "passed": False,
            "gates": {"overfit_and_freeze": False},
            "overfit": {"initial_nll": 1.0, "final_nll": 0.1862, "steps": steps},
        },
    )
    pipeline.study.write_json(
        directory / "criteria.json",
        {
            "criteria": {
                "overfit_max_final_nll": 0.1,
                "overfit_max_final_initial_ratio": 0.2,
            }
        },
    )


def test_more_overfit_updates_are_forwarded_on_fresh_retry_without_changing_the_study(setup):
    args, calls, run = setup
    commands = []

    def fail(command, seconds):
        if "dora_spectral.workflows.validation" in command:
            commands.append(command)
            path = Path(command[command.index("--directory") + 1])
            write_overfit_failure(path, 100)
            raise RuntimeError("worker exited with 1")
        run(command, seconds)

    with pytest.raises(RuntimeError, match="final NLL=0.1862.*requires final NLL < 0.1"):
        pipeline.pipeline(args, fail)
    assert commands[0][commands[0].index("--overfit-steps") + 1] == "100"
    args.validation_overfit_steps = 200

    def retry(command, seconds):
        if "dora_spectral.workflows.validation" in command:
            commands.append(command)
        run(command, seconds)

    pipeline.pipeline(args, retry)
    assert commands[-1][commands[-1].index("--overfit-steps") + 1] == "200"
    assert Path(commands[-1][commands[-1].index("--directory") + 1]).name == "validation-2"
    assert (
        pipeline.study.read_json(args.directory / "validation-1/validation.json")["passed"] is False
    )
    assert "validation_overfit_steps" not in yaml.safe_load(
        (args.directory / "config.yaml").read_text()
    )


@pytest.mark.parametrize("ranks", [None, [8, 16]])
def test_main_alerts_on_direct_validation_failure_with_rank_and_stage(setup, monkeypatch, ranks):
    args, calls, run = setup
    args.ranks = ranks
    failing = 16 if ranks else 8
    original = pipeline.pipeline
    messages = []

    def fail(command, seconds):
        target = args.directory / f"rank-{failing}" if ranks else args.directory
        if "dora_spectral.workflows.validation" in command and target / "validation-1" in command:
            write_overfit_failure(target / "validation-1", 100)
            raise RuntimeError("worker exited with 1")
        run(command, seconds)

    def launch(a, run=None, budget=None):
        return original(a, fail, budget)

    monkeypatch.setattr(pipeline, "parse_args", lambda: args)
    monkeypatch.setattr(pipeline, "pipeline", launch)
    monkeypatch.setattr(
        pipeline,
        "notification_helpers",
        lambda: SimpleNamespace(
            telegram_settings=lambda: ("test-token", "test-chat"),
            notify_stage=lambda *message: messages.append(message),
        ),
    )
    assert pipeline.main() == 1
    assert len(messages) == 1
    assert messages[0][1][0] == f"rank-{failing}/validate"
    assert messages[0][2] == "stopped"
    assert "RuntimeError" in messages[0][-1]


@pytest.mark.parametrize(
    "error",
    [RuntimeError("launch failed"), KeyboardInterrupt(), subprocess.TimeoutExpired("worker", 10)],
)
def test_pipeline_startup_interrupt_and_deadline_failures_alert_without_masking_result(
    setup, monkeypatch, error, capsys
):
    args, _, _ = setup
    messages = []

    def fail(a):
        raise error

    def notify(*message):
        messages.append(message)
        raise OSError("secret-test-token")

    monkeypatch.setattr(pipeline, "parse_args", lambda: args)
    monkeypatch.setattr(pipeline, "pipeline", fail)
    monkeypatch.setattr(
        pipeline,
        "notification_helpers",
        lambda: SimpleNamespace(
            telegram_settings=lambda: ("test-token", "test-chat"),
            notify_stage=notify,
        ),
    )
    assert pipeline.main() == 1
    assert len(messages) == 1
    assert "secret-test-token" not in capsys.readouterr().err


def test_main_without_credentials_does_not_send_alert(setup, monkeypatch):
    args, _, _ = setup
    monkeypatch.setattr(pipeline, "parse_args", lambda: args)
    monkeypatch.setattr(
        pipeline, "pipeline", lambda a: (_ for _ in ()).throw(RuntimeError("failed"))
    )
    monkeypatch.setattr(
        pipeline,
        "notification_helpers",
        lambda: SimpleNamespace(
            telegram_settings=lambda: None,
            notify_stage=lambda *a: pytest.fail("unexpected notification"),
        ),
    )
    assert pipeline.main() == 1


@pytest.mark.parametrize(
    "options",
    [
        ["--rank", "0"],
        ["--rank", "-8"],
        ["--rank", "8", "--wall-hours", "nan"],
        ["--rank", "8", "--job-seconds", "120"],
        ["--ranks", "8", "8"],
        ["--ranks", "8", "0"],
        ["--ranks"],
        ["--rank", "8", "--ranks", "16", "32"],
        ["--rank", "8", "--validation-overfit-steps", "0"],
    ],
)
def test_invalid_options(options):
    with pytest.raises(SystemExit):
        pipeline.parse_args(options)
