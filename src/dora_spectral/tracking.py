"""Save experiment settings, run identities, and execution status."""

import contextlib
import getpass
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone

from dora_spectral.common.io import read_json, write_json
from dora_spectral.common.streams import STREAM_VERSION, data_order_stream
from dora_spectral.training import BudgetExpired


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def environment():
    """Describe the source revision and dependencies used to start an experiment."""

    def git(*args):
        result = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False, close_fds=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "user": getpass.getuser(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_tracked_changes": git("status", "--porcelain", "--untracked-files=no"),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "peft", "datasets", "numpy")
        },
    }


def record_environment(directory):
    """Record the environment once, independently of resumable scientific settings."""
    path = directory / "environment.json"
    if not path.exists():
        write_json(path, environment())


def freeze(path, value):
    """Save settings or a decision once; require the same value when resuming."""
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"saved settings or decision differs; use a new directory: {path}")
    else:
        write_json(path, value)
    return value


def run_metadata(config, condition, seed, prepared):
    return {
        "backend": "peft-controlled-v2",
        "config": config.copy(),
        "condition": condition,
        "seed": seed,
        "random_streams": {"version": STREAM_VERSION, "data_order_seed": data_order_stream(seed)},
        "data_sha256": prepared["examples_sha256"],
        **({"datasets": prepared["datasets"]} if "datasets" in prepared else {}),
    }


def write_metadata(directory, metadata):
    freeze(directory / "run.json", metadata)


@contextlib.contextmanager
def record_invocation(directory, budget, **details):
    """Record completion, interruption, or failure for one execution attempt."""
    invocation = {
        "started_at": utc_now(),
        "status": "running",
        "environment": environment(),
        **details,
    }
    began = budget.elapsed
    record_environment(directory)
    write_json(directory / "status.json", invocation)
    try:
        yield invocation
        invocation["status"] = "complete"
    except BudgetExpired:
        invocation["status"] = "interrupted"
        raise
    except BaseException as error:
        invocation.update(
            status="failed", error={"type": type(error).__name__, "message": str(error)}
        )
        raise
    finally:
        invocation.update(seconds=budget.elapsed - began, finished_at=utc_now())
        with (directory / "invocations.jsonl").open("a") as handle:
            handle.write(json.dumps(invocation) + "\n")
        write_json(directory / "status.json", invocation)
