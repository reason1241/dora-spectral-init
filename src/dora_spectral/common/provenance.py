"""Fingerprint all package sources, including nested modules."""

import getpass
import hashlib
import importlib.metadata
import io
import platform
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def source_hashes():
    return {
        path.relative_to(PACKAGE_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
    }


def execution_hashes():
    """Fingerprint model, data, and training implementations for checkpoint compatibility."""
    return {
        name: value
        for name, value in source_hashes().items()
        if not name.startswith("reporting/")
        and name not in {"workflows/study.py", "workflows/experiment.py"}
    }


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=5, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def environment():
    """Capture execution-time provenance before a run, including Git state and GPU details."""
    packages = {}
    for name in ("torch", "transformers", "peft", "datasets", "numpy", "scipy", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "user": getpass.getuser(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "git_commit": _command(["git", "rev-parse", "HEAD"]),
        "git_tracked_changes": _command(["git", "status", "--porcelain", "--untracked-files=no"]),
        "packages": packages,
        "gpus": _command(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ]
        ),
    }


def record_provenance(directory, script, *, overwrite=False):
    """Save the execution environment and exact source files once per experiment."""
    from dora_spectral.common.io import read_json, write_json

    destination = directory / "provenance.json"
    snapshot = directory / "provenance/source.tar.gz"
    if destination.exists() and not overwrite:
        saved = read_json(destination)
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != saved["source_archive_sha256"]:
            raise ValueError("source snapshot checksum mismatch")
        return
    repository = PACKAGE_ROOT.parents[1]
    paths = [
        *sorted(PACKAGE_ROOT.rglob("*.py")),
        Path(script).resolve(),
        repository / "pyproject.toml",
        repository / "uv.lock",
    ]
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    temporary = snapshot.with_suffix(".tmp")
    files = {}
    with tarfile.open(temporary, "w:gz") as archive:
        for path in sorted(set(paths)):
            if path.is_symlink():
                raise ValueError(f"source snapshot requires regular files: {path}")
            relative = path.relative_to(repository).as_posix()
            contents = path.read_bytes()
            files[relative] = hashlib.sha256(contents).hexdigest()
            info = archive.gettarinfo(path, arcname=relative)
            info.size = len(contents)
            archive.addfile(info, io.BytesIO(contents))
    settings_path = directory / "settings.json"
    if settings_path.exists():
        settings = read_json(settings_path)
        expected = {
            f"src/dora_spectral/{name}": value for name, value in settings["source_sha256"].items()
        }
        expected[Path(script).resolve().relative_to(repository).as_posix()] = settings[
            "experiment_sha256"
        ]
        expected["uv.lock"] = settings["lockfile_sha256"]
        if any(files.get(name) != value for name, value in expected.items()):
            temporary.unlink()
            raise ValueError("source changed while preparing the experiment snapshot")
    temporary.replace(snapshot)
    write_json(
        destination,
        {
            "environment": environment(),
            "source_files": files,
            "source_archive": "provenance/source.tar.gz",
            "source_archive_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        },
    )
