"""Save run metadata, attempts, and completion records."""

import contextlib
import importlib.metadata
import json
import sys

from dora_spectral.common.io import write_json
from dora_spectral.common.provenance import environment, source_hashes, utc_now
from dora_spectral.common.streams import STREAM_VERSION, data_order_stream
from dora_spectral.engine.training import BudgetExpired
from dora_spectral.reporting.export import export_run


def runtime_versions():
    return {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "peft", "datasets")
    }


def run_metadata(config, condition, seed, prepared, *, sources=None):
    return {
        "backend": "peft-controlled-v1",
        "config": config.copy(),
        "condition": condition,
        "seed": seed,
        "random_streams": {
            "version": STREAM_VERSION,
            "data_order_seed": data_order_stream(seed),
        },
        "data_sha256": prepared["examples_sha256"],
        "source_sha256": source_hashes() if sources is None else sources,
        "versions": runtime_versions(),
        **({"datasets": prepared["datasets"]} if "datasets" in prepared else {}),
    }


def write_metadata(directory, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.json"
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError("run directory already belongs to a different experiment")
    write_json(path, metadata)


@contextlib.contextmanager
def record_invocation(directory, budget, **details):
    invocation = {
        "started_at": utc_now(),
        "status": "running",
        "environment": environment(),
        **details,
    }
    write_json(directory / "status.json", invocation)
    try:
        yield invocation
    except BudgetExpired:
        invocation["status"] = "interrupted"
    except BaseException as error:
        invocation.update(
            status="failed", error={"type": type(error).__name__, "message": str(error)}
        )
        raise
    finally:
        invocation.update(seconds=budget.elapsed, finished_at=utc_now())
        with (directory / "invocations.jsonl").open("a") as handle:
            handle.write(json.dumps(invocation) + "\n")
        write_json(directory / "status.json", invocation)
        try:
            destination = export_run(directory)
            print(f"Experiment evidence: {destination}", flush=True)
        except (OSError, ValueError) as error:
            if invocation["status"] == "failed":
                print(f"Evidence export failed: {error}", file=sys.stderr, flush=True)
            else:
                raise
