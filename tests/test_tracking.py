"""Tests for MLflow tracking and the Drive sync (Task 6).

The local store and the Drive store are both temp folders here: ``SQLSCALE_MLRUNS_LOCAL`` plays
``/content/mlruns`` and ``SQLSCALE_ROOT`` plays ``MyDrive/sqlscale``.
"""

import json
import shutil

import pytest
from mlflow.entities import RunStatus
from mlflow.tracking import MlflowClient

from sqlscale import paths, tracking
from sqlscale.harness.score import EvalReport


@pytest.fixture
def stores(tmp_path, monkeypatch):
    local = tmp_path / "content" / "mlruns"
    drive_root = tmp_path / "drive" / "sqlscale"
    drive_root.mkdir(parents=True)  # the project folder exists on Drive once the download has run
    monkeypatch.setenv("SQLSCALE_MLRUNS_LOCAL", str(local))
    monkeypatch.setenv("SQLSCALE_ROOT", str(drive_root))
    monkeypatch.setenv("SQLSCALE_GIT_COMMIT", "abc1234")
    return local, drive_root / "mlruns"


def client_for(store):
    return MlflowClient(tracking_uri=store.as_uri())


def test_paths_local_store_override(stores):
    local, drive = stores
    assert paths.local_mlruns_dir() == local
    assert paths.mlruns_dir() == drive


def test_run_logs_params_metrics_and_tags(stores):
    local, _ = stores
    with tracking.run("baselines", "qwen05_zero_spider", {"model": "qwen0.5b", "shots": 0, "seed": 42},
                      tags={"benchmark": "spider"}, sync=False) as active:
        import mlflow

        mlflow.log_metric("spider_dev_ex", 0.25)
        run_id = active.info.run_id

    r = client_for(local).get_run(run_id)
    assert r.info.run_name == "qwen05_zero_spider"
    assert r.data.params == {"model": "qwen0.5b", "shots": "0", "seed": "42"}
    assert r.data.metrics["spider_dev_ex"] == 0.25
    assert r.data.tags["benchmark"] == "spider"
    assert r.data.tags["git_commit"] == "abc1234"
    assert r.data.tags["seed"] == "42"
    assert r.data.tags["gpu_name"]  # "cpu" on CI, the GPU name on Colab


def test_run_requires_seed(stores):
    with pytest.raises(ValueError, match="seed"):
        with tracking.run("baselines", "no_seed", {"model": "x"}, sync=False):
            pass


def test_log_eval_metrics_and_artifacts(stores, tmp_path):
    local, _ = stores
    out = tmp_path / "eval_out"
    out.mkdir()
    (out / "scores.jsonl").write_text('{"id": "a", "correct": true}\n')
    (out / "summary.json").write_text(json.dumps({"n": 2}))
    report = EvalReport(n=2, ex=0.5, valid_rate=1.0, by_difficulty={"easy": 1.0, "extra": 0.0},
                        n_gold_error=0, n_missing=0, n_truncated=1)

    with tracking.run("baselines", "eval", {"seed": 42}, sync=False) as active:
        tracking.log_eval(report, "spider_dev", out)
        run_id = active.info.run_id

    c = client_for(local)
    m = c.get_run(run_id).data.metrics
    assert m["spider_dev_ex"] == 0.5
    assert m["spider_dev_valid_rate"] == 1.0
    assert m["spider_dev_ex_easy"] == 1.0
    assert m["spider_dev_ex_extra"] == 0.0
    assert m["spider_dev_n"] == 2
    assert m["spider_dev_n_truncated"] == 1
    names = {a.path for a in c.list_artifacts(run_id, "eval/spider_dev")}
    assert names == {"eval/spider_dev/scores.jsonl", "eval/spider_dev/summary.json"}


def test_sync_is_idempotent_and_keeps_existing_runs(stores, tmp_path):
    local, drive = stores
    out = tmp_path / "eval_out"
    out.mkdir()
    (out / "scores.jsonl").write_text("{}\n")
    (out / "summary.json").write_text("{}")
    report = EvalReport(n=1, ex=1.0, valid_rate=1.0, by_difficulty={"easy": 1.0}, n_gold_error=0, n_missing=0)

    # Session 1: one run, synced to Drive when the context exits.
    with tracking.run("baselines", "run_a", {"seed": 1}) as a:
        tracking.log_eval(report, "spider_dev", out)
    a_id, exp_id = a.info.run_id, a.info.experiment_id
    a_dir = drive / exp_id / a_id
    assert (a_dir / "meta.yaml").exists()
    a_files = {p.relative_to(a_dir): p.read_bytes() for p in a_dir.rglob("*") if p.is_file()}

    # Session 2: Colab restarted, local store is gone.
    shutil.rmtree(local)
    with tracking.run("baselines", "run_b", {"seed": 2}, sync=False) as b:
        pass
    assert b.info.experiment_id == exp_id  # same experiment, not a second "baselines"
    tracking.sync_to_drive()
    tracking.sync_to_drive()  # twice: no error, no change

    # Run A on Drive is untouched although it is not in the local store any more.
    assert {p.relative_to(a_dir): p.read_bytes() for p in a_dir.rglob("*") if p.is_file()} == a_files

    # The Drive store reads on its own, artifacts included, with the local store deleted.
    shutil.rmtree(local)
    c = client_for(drive)
    exps = [e for e in c.search_experiments() if e.name == "baselines"]
    assert len(exps) == 1
    runs = c.search_runs([exp_id])
    assert {r.info.run_name for r in runs} == {"run_a", "run_b"}
    assert c.get_run(b.info.run_id).info.run_name == "run_b"  # no metrics, no artifacts: empty folders copied
    assert {x.path for x in c.list_artifacts(a_id, "eval/spider_dev")} == {
        "eval/spider_dev/scores.jsonl", "eval/spider_dev/summary.json"}
    assert c.get_run(a_id).info.artifact_uri.startswith(drive.as_uri())


def test_failed_run_is_marked_and_still_synced(stores):
    _, drive = stores
    with pytest.raises(RuntimeError):
        with tracking.run("baselines", "crash", {"seed": 0}) as active:
            raise RuntimeError("out of memory")
    run_id = active.info.run_id
    local = stores[0]
    tree = lambda root: sorted(str(x.relative_to(root)) for x in root.rglob("*")) if root.exists() else "missing"
    assert list(drive.glob(f"*/{run_id}/meta.yaml")), f"run {run_id} not on Drive. drive={tree(drive)} local={tree(local)}"
    r = client_for(drive).get_run(run_id)
    assert r.info.status == RunStatus.to_string(RunStatus.FAILED)


def test_sync_refuses_when_drive_missing(stores):
    _, drive = stores
    shutil.rmtree(drive.parent)
    with pytest.raises(FileNotFoundError, match="mounted"):
        tracking.sync_to_drive()
