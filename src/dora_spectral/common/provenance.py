"""Fingerprint all package sources, including nested modules."""

import hashlib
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
