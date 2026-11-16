"""Copy small experiment evidence into reports without loading models or checkpoints."""

import argparse
import getpass
import hashlib
import json
import shutil
from pathlib import Path

from dora_spectral.common.provenance import environment as environment
from dora_spectral.common.provenance import utc_now as utc_now

EVIDENCE_SUFFIXES = {
    ".json",
    ".jsonl",
    ".log",
    ".xml",
    ".yaml",
    ".yml",
    ".csv",
    ".png",
    ".svg",
    ".pdf",
    ".md",
    ".txt",
}


def report_directory(directory, reports=Path("reports"), user=None):
    """Preserve the path below outputs/ or runs/ under reports/<user>/."""
    user = getpass.getuser() if user is None else user
    if not user or user in {".", ".."} or Path(user).name != user or "\\" in user:
        raise ValueError("report user must be a single, nonempty path component")
    source = directory.resolve()
    for root in ("outputs", "runs"):
        if source.is_relative_to(Path(root).resolve()):
            relative = source.relative_to(Path(root).resolve())
            break
    else:
        identity = hashlib.sha256(str(source).encode()).hexdigest()[:12]
        relative = Path("external") / f"{source.name}-{identity}"
    return reports.resolve() / user / relative


def _recorded_user(directory):
    for name in ("status.json", "invocations.jsonl", "run.json", "provenance.json"):
        path = directory / name
        if not path.exists():
            continue
        text = path.read_text()
        records = [text] if name.endswith(".json") else reversed(text.splitlines())
        for record in records:
            try:
                saved = json.loads(record)
            except ValueError:
                continue
            if isinstance(saved, dict) and isinstance(saved.get("environment"), dict):
                user = saved["environment"].get("user")
                if isinstance(user, str) and user:
                    return user
    return None


def export_experiment(directory, reports=Path("reports"), user=None):
    """Copy analysis evidence and source snapshots, excluding datasets and checkpoints."""
    source = directory.resolve()
    if source == reports.resolve():
        raise ValueError("raw runs and reports must use separate, non-nested directories")
    # Analysis can run directly on shared reports without creating another report tree.
    if source.is_relative_to(reports.resolve()):
        return source
    destination = report_directory(
        source, reports, _recorded_user(source) if user is None else user
    )
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("raw runs and reports must use separate, non-nested directories")
    evidence = []
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        if any((source / parent).is_symlink() for parent in (relative, *relative.parents)):
            continue
        if any(part in {".cache", "svd"} for part in relative.parts):
            continue
        if "data" in relative.parts and path.name not in {"prepared.json", "test-prepared.json"}:
            continue
        if path.suffix not in EVIDENCE_SUFFIXES and relative.parts[-2:] != (
            "provenance",
            "source.tar.gz",
        ):
            continue
        target = destination / relative
        if path.name in {"settings.json", "study.json", "run.json"} and target.exists():
            if json.loads(target.read_text()) != json.loads(path.read_text()):
                raise ValueError(f"report destination belongs to a different experiment: {target}")
        evidence.append((path, target))
    for path, target in evidence:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copy2(path, temporary)
        temporary.replace(target)
    return destination


def export_run(directory, reports=Path("reports"), user=None):
    """Export a recorded run's evidence without model weights or prepared examples."""
    if not (directory / "run.json").exists():
        raise ValueError(f"no run.json found: {directory}")
    return export_experiment(directory, reports, user)


def export_runs(directory, reports=Path("reports"), user=None):
    if (directory / "settings.json").exists() or any(directory.glob("rank-*/settings.json")):
        return [export_experiment(directory, reports, user)]
    candidates = sorted(
        path.parent for path in directory.rglob("run.json") if not path.is_symlink()
    )
    if not candidates:
        raise ValueError(f"no run.json files found under {directory}")
    return [export_run(path, reports, user) for path in candidates]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, default=Path("runs"), help="one run or a campaign root"
    )
    parser.add_argument(
        "--reports", type=Path, default=Path("reports"), help="evidence destination"
    )
    parser.add_argument(
        "--user", help="override report user; default: recorded execution user or current OS user"
    )
    args = parser.parse_args()
    for destination in export_runs(args.runs, args.reports, args.user):
        print(f"Experiment evidence: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
