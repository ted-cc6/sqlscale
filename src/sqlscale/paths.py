"""Where data, runs and the MLflow store live.

On Colab everything sits under Google Drive (``/content/drive/MyDrive/sqlscale``).
Set ``SQLSCALE_ROOT`` to point somewhere else (CI, a local machine, SageMaker).
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ROOT = Path("/content/drive/MyDrive/sqlscale")


def root() -> Path:
    """Project root, read from ``SQLSCALE_ROOT`` at call time so tests can override it."""
    return Path(os.environ.get("SQLSCALE_ROOT", str(DEFAULT_ROOT)))


DRIVE_ROOT: Path = root()


def data_dir() -> Path:
    """Benchmarks and corpora: ``<root>/data``."""
    return root() / "data"


def runs_dir() -> Path:
    """Per run outputs (predictions, scores, checkpoints): ``<root>/runs``."""
    return root() / "runs"


def mlruns_dir() -> Path:
    """File based MLflow tracking store: ``<root>/mlruns``."""
    return root() / "mlruns"


DEFAULT_LOCAL_MLRUNS = Path("/content/mlruns")


def local_mlruns_dir() -> Path:
    """Fast local MLflow store used during a session (``/content/mlruns`` on Colab).

    Runs are written here and copied to ``mlruns_dir()`` on Drive by ``tracking.sync_to_drive``.
    Override with ``SQLSCALE_MLRUNS_LOCAL``.
    """
    return Path(os.environ.get("SQLSCALE_MLRUNS_LOCAL", str(DEFAULT_LOCAL_MLRUNS)))
