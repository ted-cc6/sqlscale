from pathlib import Path

import sqlscale
from sqlscale import paths


def test_version():
    assert sqlscale.__version__ == "0.0.1"


def test_paths_follow_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SQLSCALE_ROOT", str(tmp_path))
    assert paths.root() == tmp_path
    assert paths.data_dir() == tmp_path / "data"
    assert paths.runs_dir() == tmp_path / "runs"
    assert paths.mlruns_dir() == tmp_path / "mlruns"


def test_default_root(monkeypatch):
    monkeypatch.delenv("SQLSCALE_ROOT", raising=False)
    assert paths.root() == Path("/content/drive/MyDrive/sqlscale")
