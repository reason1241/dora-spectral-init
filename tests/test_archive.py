import fcntl
import hashlib
import io
import json
import subprocess
import sys
import tarfile

import pytest

from dora_spectral.common.io import write_json
from dora_spectral.reporting.archive import create, restore, verify


@pytest.fixture
def experiment_root(tmp_path):
    root = tmp_path / "experiment"
    write_json(root / "settings.json", {"seed": 101})
    write_json(root / "data/prepared.json", {"dataset": "test"})
    write_json(root / "confirmation/run/training-summary.json", {"step": 1})
    (root / "confirmation/run/checkpoint.pt").write_bytes(b"checkpoint")
    (root / "confirmation/run/training.jsonl").write_bytes(b'{"step":1}\n{"partial":')
    (root / "experiment.lock").touch()
    (root / "pending.tmp").write_bytes(b"unfinished")
    snapshot = root / "provenance/source.tar.gz"
    snapshot.parent.mkdir()
    snapshot.write_bytes(b"source snapshot")
    write_json(
        root / "provenance.json",
        {
            "source_archive": "provenance/source.tar.gz",
            "source_archive_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        },
    )
    return root


@pytest.mark.parametrize("mode", ["analysis", "resume"])
def test_archive_round_trip(experiment_root, tmp_path, mode):
    archive = tmp_path / f"{mode}.tar.gz"
    manifest = create(experiment_root, archive, mode=mode)
    assert verify(archive) == manifest
    restored = tmp_path / "restored"
    assert restore(archive, restored) == manifest
    assert (restored / "confirmation/run/training.jsonl").read_bytes() == (
        experiment_root / "confirmation/run/training.jsonl"
    ).read_bytes()
    assert (restored / "settings.json").read_bytes() == (
        experiment_root / "settings.json"
    ).read_bytes()
    assert (restored / "provenance/source.tar.gz").exists()
    assert (restored / "confirmation/run/checkpoint.pt").exists() == (mode == "resume")
    assert (restored / "data/prepared.json").exists() == (mode == "resume")
    assert not (restored / "experiment.lock").exists()
    assert not (restored / "pending.tmp").exists()
    with pytest.raises(FileExistsError):
        restore(archive, restored)
    with pytest.raises(FileExistsError):
        create(experiment_root, archive, mode=mode)


def test_active_experiment_and_nested_archive_rejected(experiment_root, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        create(experiment_root, experiment_root / "archive.tar.gz", mode="analysis")
    with (experiment_root / "experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="active"):
            create(experiment_root, tmp_path / "active.tar.gz", mode="analysis")
    (experiment_root / "linked.json").symlink_to(experiment_root / "settings.json")
    with pytest.raises(ValueError, match="symlinks"):
        create(experiment_root, tmp_path / "linked.tar.gz", mode="analysis")


def test_resume_requires_data_source_and_checkpoints(experiment_root, tmp_path):
    (experiment_root / "confirmation/run/checkpoint.pt").unlink()
    with pytest.raises(ValueError, match="checkpoint missing"):
        create(experiment_root, tmp_path / "missing.tar.gz", mode="resume")
    (experiment_root / "data/prepared.json").unlink()
    with pytest.raises(ValueError, match="prepared data"):
        create(experiment_root, tmp_path / "missing.tar.gz", mode="resume")


def test_rank_sweep_resume_contains_shared_data_and_rank_provenance(experiment_root, tmp_path):
    rank = experiment_root / "rank-4"
    rank.mkdir()
    (experiment_root / "provenance.json").rename(rank / "provenance.json")
    (experiment_root / "provenance").rename(rank / "provenance")
    manifest = create(experiment_root, tmp_path / "ranks.tar.gz", mode="resume")
    assert "rank-4/provenance/source.tar.gz" in manifest["files"]
    assert "data/prepared.json" in manifest["files"]


@pytest.mark.parametrize("damage", ["checksum", "traversal", "symlink", "missing"])
def test_bad_archive_is_rejected_before_restore(experiment_root, tmp_path, damage):
    archive = tmp_path / "original.tar.gz"
    create(experiment_root, archive, mode="analysis")
    damaged = tmp_path / "damaged.tar.gz"
    with tarfile.open(archive, "r:gz") as original, tarfile.open(damaged, "w:gz") as output:
        for member in original.getmembers():
            contents = original.extractfile(member).read()
            if member.name == "archive.json" and damage == "traversal":
                manifest = json.loads(contents)
                manifest["files"]["../../escape"] = manifest["files"].pop("settings.json")
                contents = json.dumps(manifest).encode()
            elif member.name == "files/settings.json":
                if damage == "missing":
                    continue
                if damage == "checksum":
                    contents = b"changed"
                if damage == "symlink":
                    member.type = tarfile.SYMTYPE
                    member.linkname = "/tmp/escape"
            member.size = len(contents)
            output.addfile(member, io.BytesIO(contents))
    destination = tmp_path / "restored"
    with pytest.raises(ValueError):
        restore(damaged, destination)
    assert not destination.exists()


def test_archive_cli_has_no_training_dependencies(experiment_root, tmp_path):
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'transformers', 'peft', 'numpy', 'scipy'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from dora_spectral.reporting.archive import main
main(sys.argv[1:])
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "create",
            "--source",
            str(experiment_root),
            "--archive",
            str(tmp_path / "stdlib.tar.gz"),
            "--mode",
            "analysis",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "verified files" in result.stdout


def test_restored_checkpoint_resumes_same_training_trajectory(experiment_root, tmp_path):
    import copy

    import torch
    from test_training import tiny_model

    from dora_spectral.adapters.model import attach
    from dora_spectral.common.provenance import record_provenance
    from dora_spectral.engine.training import Budget, train
    from experiments import metamathqa

    # Capture actual source; training settings below belong to this tiny CPU fixture.
    (experiment_root / "settings.json").unlink()
    record_provenance(experiment_root, metamathqa.__file__, overwrite=True)
    model = tiny_model()
    attach(model, "D-R", rank=2, gamma=1, seed=2)
    partial_model = copy.deepcopy(model)
    rows = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}]
    config = dict(
        learning_rate=0.01,
        batch_size=1,
        microbatch_size=1,
        epochs=3,
        warmup_fraction=0.03,
        pad_id=0,
    )
    metadata = {"condition": "D-R", "seed": 0}
    run = experiment_root / "confirmation/run"
    # Replace the synthetic fixture logs and checkpoint with real training state.
    for path in run.iterdir():
        path.unlink()
    train(model, rows, config, 0, 3, tmp_path / "full", Budget(1000), metadata, device="cpu")
    train(partial_model, rows, config, 0, 1, run, Budget(1000), metadata, device="cpu")
    archive = tmp_path / "resume.tar.gz"
    create(experiment_root, archive, mode="resume")
    restored = tmp_path / "restored"
    restore(archive, restored)
    resumed_model = tiny_model()
    attach(resumed_model, "D-R", rank=2, gamma=1, seed=2)
    restored_run = restored / "confirmation/run"
    train(resumed_model, rows, config, 0, 3, restored_run, Budget(1000), metadata, device="cpu")
    for left, right in zip(model.parameters(), resumed_model.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    full = torch.load(tmp_path / "full/checkpoint.pt", weights_only=False)
    resumed = torch.load(restored_run / "checkpoint.pt", weights_only=False)
    torch.testing.assert_close(full["optimizer"], resumed["optimizer"], atol=0, rtol=0)
