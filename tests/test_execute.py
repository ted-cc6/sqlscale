"""Tests for execute_sql (Binjie's core, promoted from the M0 lab)."""

from sqlscale.harness.execute import execute_sql


def test_simple_select(db):
    r = execute_sql(db, "SELECT count(*) FROM singer")
    assert r.ok and r.rows == [(5,)]


def test_syntax_error(db):
    r = execute_sql(db, "SELEC 1")
    assert not r.ok and "syntax" in r.error.lower()


def test_write_and_attach_refused(db, tmp_path):
    before = db.read_bytes()
    for q in [
        "DROP TABLE singer",
        "UPDATE singer SET age = 0",
        f"ATTACH '{tmp_path / 'x.db'}' AS x",
        "PRAGMA journal_mode = DELETE",
    ]:
        assert not execute_sql(db, q).ok, q
    assert db.read_bytes() == before and not (tmp_path / "x.db").exists()


def test_attach_after_comment_refused(db, tmp_path):
    q = f"-- note\nATTACH '{tmp_path / 'y.db'}' AS y"
    assert not execute_sql(db, q).ok and not (tmp_path / "y.db").exists()


def test_timeout(db):
    q = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c"
    r = execute_sql(db, q, timeout_s=0.5)
    assert not r.ok and r.elapsed_s < 2.0 and r.error.startswith("timeout")


def test_row_limit(db):
    r = execute_sql(db, "SELECT * FROM singer, concert", max_rows=10)
    assert r.ok and len(r.rows) == 10 and r.truncated


def test_non_utf8_text(db):
    r = execute_sql(db, "SELECT name FROM singer")
    assert r.ok and len(r.rows) == 5
