"""Copy measurements, predictions, decisions, and figures for sharing."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from dora_spectral.common.io import read_json

EVIDENCE_SUFFIXES = {".json", ".jsonl", ".csv", ".png", ".svg", ".pdf", ".md", ".txt", ".log"}


def export_experiment(source, destination):
    """Copy report evidence to destination, excluding tokenized data and model weights.

    Checkpoints and weight snapshots stay with their producer for offline weight analysis.

    Existing matching conditions may be refreshed; other conditions remain in place.
    Settings and run identities must agree before any files are copied.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("source and destination must be separate, non-nested directories")
    files = []
    protected = []
    for identity in source.rglob("run.json"):
        relative = identity.parent.relative_to(source)
        target = destination / relative
        target_status = target / "status.json"
        source_status = identity.parent / "status.json"
        if target_status.exists() and read_json(target_status)["status"] == "complete":
            if not source_status.exists() or read_json(source_status)["status"] != "complete":
                protected.append(relative)
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if not path.is_file():
            continue
        if any(part in {"svd", ".cache", "snapshots"} for part in relative.parts):
            continue
        if "data" in relative.parts and relative.as_posix() not in {
            "data/prepared.json",
            "data/test-prepared.json",
        }:
            continue
        if any(part.startswith("checkpoint-") for part in relative.parts):
            continue
        if path.suffix not in EVIDENCE_SUFFIXES:
            continue
        if path.name == "environment.json":
            canonical = json.dumps(read_json(path), sort_keys=True, separators=(",", ":")).encode()
            relative = (
                relative.parent / "environments" / (hashlib.sha256(canonical).hexdigest() + ".json")
            )
        elif path.name not in {"invocations.jsonl", "run.json"} and any(
            relative.is_relative_to(root) for root in protected
        ):
            continue
        target = destination / relative
        if (
            path.name in {"settings.json", "run.json", "selection.json", "promotions.json"}
            and target.exists()
        ):
            if read_json(path) != read_json(target):
                raise ValueError(f"destination belongs to a different experiment: {target}")
        if path.name in {"predictions.json", "metrics.json"} and target.exists():
            roots = [parent for parent in path.parents if (parent / "run.json").exists()]
            root = roots[0] if roots else None
            if root is not None:
                target_root = destination / root.relative_to(source)
                statuses = [parent / "status.json" for parent in (root, target_root)]
                complete = all(
                    status.exists() and read_json(status)["status"] == "complete"
                    for status in statuses
                )
                if complete and read_json(path) != read_json(target):
                    raise ValueError(f"conflicting completed result: {target}")
        files.append((path, target))
    if not files:
        raise ValueError(f"no experiment evidence under {source}")
    for path, target in files:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        if path.name == "invocations.jsonl" and target.exists():
            entries = [
                json.loads(line)
                for file in (target, path)
                for line in file.read_text().splitlines()
                if line.strip()
            ]
            unique = {json.dumps(entry, sort_keys=True): entry for entry in entries}
            temporary.write_text("".join(key + "\n" for key in sorted(unique)))
        else:
            shutil.copy2(path, temporary)
        temporary.replace(target)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    print(f"Experiment evidence: {export_experiment(args.source, args.destination)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
