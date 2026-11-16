"""Create, verify, and restore explicit experiment archives."""

import argparse
import fcntl
import hashlib
import json
import shutil
import tarfile
import tempfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

from dora_spectral.common.provenance import utc_now

CHUNK_SIZE = 1024 * 1024
WEIGHT_SUFFIXES = {".pt", ".pth", ".bin", ".ckpt", ".safetensors"}


def checksum(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
        digest.update(chunk)
    return digest.hexdigest()


def safe_name(name):
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.as_posix() != name
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
    ):
        raise ValueError(f"unsafe archive path: {name}")
    return path


def verify(archive_path):
    """Return the manifest after verifying every file, size, checksum, and member path."""
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(set(names)) != len(names) or any(not member.isfile() for member in members):
            raise ValueError("archive must contain distinct regular files")
        if "archive.json" not in names:
            raise ValueError("archive manifest missing")
        manifest_file = archive.extractfile("archive.json")
        if manifest_file is None:
            raise ValueError("archive manifest missing")
        manifest = json.load(manifest_file)
        expected = {"archive.json"}
        if manifest["mode"] not in ("analysis", "resume") or manifest["schema_version"] != 1:
            raise ValueError("unsupported archive format")
        for relative, record in manifest["files"].items():
            safe_name(relative)
            name = f"files/{relative}"
            expected.add(name)
            if name not in names:
                raise ValueError(f"archive file missing: {relative}")
            member = archive.getmember(name)
            stream = archive.extractfile(member)
            if (
                member.size != record["size"]
                or stream is None
                or checksum(stream) != record["sha256"]
            ):
                raise ValueError(f"archive checksum/size mismatch: {relative}")
        if set(names) != expected:
            raise ValueError("archive members differ from manifest")
        return manifest


def create(source, destination, *, mode):
    """Archive an idle experiment root; analysis mode excludes data and weights."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if mode not in ("analysis", "resume"):
        raise ValueError("choose analysis or resume archive mode")
    if not source.is_dir():
        raise ValueError("archive source must be an existing directory")
    if destination.is_relative_to(source):
        raise ValueError("write the archive outside its source directory")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for path in sorted(source.rglob("*.lock")):
            if path.is_symlink():
                raise ValueError(f"symlinks are not archived: {path}")
            lock = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("experiment is active; stop it before archiving") from error
        if mode == "resume":
            provenance_paths = list(source.glob("provenance.json")) + list(
                source.glob("rank-*/provenance.json")
            )
            if not provenance_paths or not (source / "data/prepared.json").exists():
                raise ValueError("resume archive requires experiment provenance and prepared data")
            for provenance_path in provenance_paths:
                provenance = json.loads(provenance_path.read_text())
                snapshot = provenance_path.parent / safe_name(provenance["source_archive"])
                with snapshot.open("rb") as stream:
                    if checksum(stream) != provenance["source_archive_sha256"]:
                        raise ValueError("source snapshot checksum mismatch")
            for summary in source.rglob("training-summary.json"):
                if not summary.with_name("checkpoint.pt").is_file():
                    raise ValueError(f"resume checkpoint missing: {summary.parent}")
        files = []
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"symlinks are not archived: {path}")
            if not path.is_file() or path.suffix in {".lock", ".tmp"}:
                continue
            relative = path.relative_to(source)
            if mode == "analysis" and (
                relative.parts[0] in {"data", ".cache"} or path.suffix in WEIGHT_SUFFIXES
            ):
                continue
            safe_name(relative.as_posix())
            with path.open("rb") as stream:
                files.append(
                    (
                        path,
                        relative.as_posix(),
                        {"size": path.stat().st_size, "sha256": checksum(stream)},
                    )
                )
        if not files:
            raise ValueError("no experiment files to archive")
        manifest = {
            "schema_version": 1,
            "mode": mode,
            "created_at": utc_now(),
            "source_name": source.name,
            "files": {name: record for _, name, record in files},
        }
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            temporary = Path(temporary)
            manifest_path = temporary / "archive.json"
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            bundle = temporary / "archive.tar.gz"
            with tarfile.open(bundle, "w:gz") as archive:
                archive.add(manifest_path, arcname="archive.json", recursive=False)
                for path, name, _ in files:
                    archive.add(path, arcname=f"files/{name}", recursive=False)
            verify(bundle)
            if destination.exists():
                raise FileExistsError(destination)
            bundle.rename(destination)
    return manifest


def restore(archive_path, destination):
    """Verify and restore into a new directory, preserving the stored relative layout."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    manifest = verify(archive_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        restored = Path(temporary) / "restored"
        restored.mkdir()
        with tarfile.open(archive_path, "r:gz") as archive:
            for name, record in manifest["files"].items():
                path = restored / safe_name(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = archive.extractfile(f"files/{name}")
                with path.open("wb") as output:
                    shutil.copyfileobj(stream, output, CHUNK_SIZE)
                with path.open("rb") as output:
                    if (
                        path.stat().st_size != record["size"]
                        or checksum(output) != record["sha256"]
                    ):
                        raise ValueError(f"restored file checksum mismatch: {name}")
        if destination.exists():
            raise FileExistsError(destination)
        restored.rename(destination)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("create")
    pack.add_argument("--source", type=Path, required=True)
    pack.add_argument("--archive", type=Path, required=True)
    pack.add_argument("--mode", choices=("analysis", "resume"), required=True)
    check = commands.add_parser("verify")
    check.add_argument("--archive", type=Path, required=True)
    unpack = commands.add_parser("restore")
    unpack.add_argument("--archive", type=Path, required=True)
    unpack.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "create":
        manifest = create(args.source, args.archive, mode=args.mode)
    elif args.command == "verify":
        manifest = verify(args.archive)
    else:
        manifest = restore(args.archive, args.directory)
    print(f"{args.command}: {manifest['mode']} archive, {len(manifest['files'])} verified files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
