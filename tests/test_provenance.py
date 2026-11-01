from dora_spectral.common import provenance
from dora_spectral.workflows import experiment, study


def test_nested_sources_are_distinct_and_changes_are_detected(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "PACKAGE_ROOT", tmp_path)
    for folder in ("adapters", "engine"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "__init__.py").write_text("")
    source = tmp_path / "engine" / "training.py"
    source.write_text("original")
    (tmp_path / "checkpoint.pt").write_bytes(b"not source")

    before = study.sources()
    assert before == experiment.source_hashes()
    assert set(before) == {"adapters/__init__.py", "engine/__init__.py", "engine/training.py"}

    source.write_text("changed")
    assert study.sources()["engine/training.py"] != before["engine/training.py"]
    source.unlink()
    assert "engine/training.py" not in study.sources()
