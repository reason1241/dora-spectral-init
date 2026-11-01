import fcntl
import importlib.util
import subprocess
import sys
from pathlib import Path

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
                config = yaml.safe_load((args.directory / "config.yaml").read_text())
                study_dir = args.directory / "study"
                pipeline.study.write_json(study_dir / "study.json", {
                    "config": config, "data": str((args.directory / "data").resolve()),
                    "source_sha256": pipeline.study.sources(),
                    "versions": pipeline.study.versions(),
                })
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
    assert calls == list(pipeline.STAGES[pipeline.STAGES.index("screen"):])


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


def test_validation_must_pass_even_if_command_exits_successfully(setup):
    args, calls, run = setup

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


@pytest.mark.parametrize("options", [
    ["--rank", "0"], ["--rank", "-8"], ["--rank", "8", "--wall-hours", "nan"],
    ["--rank", "8", "--job-seconds", "120"],
])
def test_invalid_options(options):
    with pytest.raises(SystemExit):
        pipeline.parse_args(options)
