"""MLflow tracking: a local file store during the session, copied to Google Drive afterwards.

Why two stores: MLflow writes many small files, and writing them straight to the Drive mount is slow and can
leave half written runs if Colab disconnects. So runs go to ``paths.local_mlruns_dir()`` (``/content/mlruns``)
and ``sync_to_drive()`` copies them to ``paths.mlruns_dir()`` (``MyDrive/sqlscale/mlruns``).

Two details make the copy work:

* The file store writes absolute artifact locations (``file:///content/mlruns/...``) into every ``meta.yaml``.
  Those are rewritten to the Drive location on the way up (and back on the way down), so the Drive store can be
  opened on its own later.
* A new Colab session starts with an empty local store. Before a run, the experiment folders from Drive (only their
  ``meta.yaml``, no runs) are copied down, so ``set_experiment("baselines")`` finds the existing experiment ID
  instead of creating a second experiment with the same name.

The sync only adds and updates files. It never deletes anything on Drive.

MLflow 3 keeps the file store in maintenance mode and refuses it unless ``MLFLOW_ALLOW_FILE_STORE=true``. This
module sets that flag (unless it is already set). The file store is kept on purpose: a run is a plain folder, so
copying it to Drive is a file copy, while a SQLite store cannot be merged across sessions by copying files.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Iterator

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # before mlflow creates any store

import mlflow  # noqa: E402

from sqlscale import paths
from sqlscale.harness.score import EvalReport  # noqa: E402

META = "meta.yaml"
TRASH = ".trash"
EVAL_ARTIFACTS = ("scores.jsonl", "summary.json")


def _uri(p: Path) -> str:
    # Same form MLflow uses for a local store root, so the text replacement below matches.
    return Path(os.path.abspath(p)).as_uri()


def _rewrite(text: str, src: Path, dst: Path) -> str:
    return text.replace(_uri(src) + "/", _uri(dst) + "/")


def _ensure_store(store: Path) -> None:
    # The file store expects <root>/.trash and only creates it when it sets up a new root itself. Roots made by
    # this module (the Drive copy, or a local store recreated after a restart) would lack it, and MLflow then
    # fails to find runs.
    (store / TRASH).mkdir(parents=True, exist_ok=True)


def _experiment_dirs(store: Path) -> list[Path]:
    if not store.is_dir():
        return []
    return [d for d in sorted(store.iterdir()) if d.is_dir() and not d.name.startswith(".") and (d / META).exists()]


def _pull_experiments(drive: Path, local: Path) -> None:
    """Copy each experiment's ``meta.yaml`` from Drive into the local store if the local store lacks it."""
    for exp in _experiment_dirs(drive):
        target = local / exp.name / META
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_rewrite((exp / META).read_text(), drive, local))


def _copy_tree(src_dir: Path, dst_dir: Path, src_root: Path, dst_root: Path) -> None:
    """Copy new or changed files from ``src_dir`` to ``dst_dir``. ``meta.yaml`` paths are rewritten."""
    for src in sorted(src_dir.rglob("*")):
        dst = dst_dir / src.relative_to(src_dir)
        if src.is_dir():
            # Empty folders matter: MLflow only accepts a run folder that has metrics/, params/ and artifacts/.
            dst.mkdir(parents=True, exist_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.name == META:
            text = _rewrite(src.read_text(), src_root, dst_root)
            if not dst.exists() or dst.read_text() != text:
                dst.write_text(text)
        else:
            s = src.stat()
            if dst.exists():
                d = dst.stat()
                if d.st_size == s.st_size and d.st_mtime >= s.st_mtime:
                    continue
            shutil.copy2(src, dst)


def sync_to_drive() -> None:
    """Copy local runs to the Drive store. Safe to call any number of times; never deletes."""
    if not paths.root().is_dir():
        raise FileNotFoundError(
            f"{paths.root()} does not exist. Is Google Drive mounted? Mount it, then call sync_to_drive() again; "
            f"the local runs are still in {paths.local_mlruns_dir()}."
        )
    local, drive = paths.local_mlruns_dir(), paths.mlruns_dir()
    _ensure_store(drive)
    for exp in _experiment_dirs(local):
        _copy_tree(exp, drive / exp.name, local, drive)


def git_commit() -> str:
    """Commit of the installed package: env override, pip's record of a git install, a git checkout, or 'unknown'."""
    env = os.environ.get("SQLSCALE_GIT_COMMIT")
    if env:
        return env
    try:
        info = json.loads(metadata.distribution("sqlscale").read_text("direct_url.json") or "{}")
        commit = info.get("vcs_info", {}).get("commit_id")
        if commit:
            return commit
    except Exception:
        pass
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "cpu"


@contextmanager
def run(
    experiment: str,
    run_name: str,
    params: dict,
    tags: dict | None = None,
    sync: bool = True,
) -> Iterator[mlflow.ActiveRun]:
    """Start an MLflow run in the local store and yield it.

    ``params`` must contain ``seed``. Every run is tagged with ``git_commit``, ``gpu_name`` and ``seed``.
    If the block raises, the run is marked FAILED and the error is re-raised. With ``sync=True`` the run is copied
    to Drive when the block exits, failed or not.
    """
    if "seed" not in params:
        raise ValueError("params must include 'seed' (use the few shot or training seed; greedy runs still have one)")
    local = paths.local_mlruns_dir()
    _ensure_store(local)
    _pull_experiments(paths.mlruns_dir(), local)
    mlflow.set_tracking_uri(_uri(local))
    mlflow.set_experiment(experiment)
    all_tags = {"git_commit": git_commit(), "gpu_name": gpu_name(), "seed": str(params["seed"]), **(tags or {})}
    try:
        with mlflow.start_run(run_name=run_name, tags=all_tags) as active:
            mlflow.log_params(params)
            yield active
    finally:
        if sync:
            sync_to_drive()


def _metric_key(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", s).strip("_") or "unknown"


def log_eval(report: EvalReport, prefix: str, out_dir: Path) -> None:
    """Log an evaluation report to the active run.

    Metrics: ``{prefix}_ex``, ``{prefix}_valid_rate``, ``{prefix}_ex_{difficulty}``, plus the counts ``{prefix}_n``,
    ``_n_gold_error``, ``_n_missing``, ``_n_truncated``. Artifacts: ``scores.jsonl`` and ``summary.json`` from
    ``out_dir`` (the folder given to ``evaluate``) under ``eval/{prefix}/``.
    """
    out_dir = Path(out_dir)
    missing = [n for n in EVAL_ARTIFACTS if not (out_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"{out_dir} lacks {missing}; pass the out_dir that evaluate() wrote to")
    metrics = {
        f"{prefix}_ex": report.ex,
        f"{prefix}_valid_rate": report.valid_rate,
        f"{prefix}_n": report.n,
        f"{prefix}_n_gold_error": report.n_gold_error,
        f"{prefix}_n_missing": report.n_missing,
        f"{prefix}_n_truncated": report.n_truncated,
    }
    for difficulty, acc in report.by_difficulty.items():
        metrics[f"{prefix}_ex_{_metric_key(difficulty)}"] = acc
    mlflow.log_metrics(metrics)
    for name in EVAL_ARTIFACTS:
        mlflow.log_artifact(str(out_dir / name), artifact_path=f"eval/{prefix}")
