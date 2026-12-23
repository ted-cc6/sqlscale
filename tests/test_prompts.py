"""Tests for schema serialisation, prompt building, SQL extraction and the resumable runner (Task 5)."""

import json
import sqlite3

import pytest

from sqlscale.data import Example
from sqlscale.harness.agreement import agreement, official_skip_reason
from sqlscale.infer.hf import batches_by_length, prompt_token_stats
from sqlscale.infer.runner import predict
from sqlscale.prompts.build import SYSTEM_PROMPT, build_messages, extract_sql, pick_few_shot
from sqlscale.prompts.schema import serialize_schema


def ex(id, db_id="concert_singer", benchmark="spider", evidence=None, gold="SELECT 1", db_path="x.sqlite"):
    return Example(id=id, benchmark=benchmark, db_id=db_id, question=f"question {id}?", gold_sql=gold,
                   db_path=db_path, difficulty="easy", evidence=evidence)


# serialize_schema


def test_schema_tables_in_master_order(db):
    s = serialize_schema(db)
    assert "CREATE TABLE singer" in s and "CREATE TABLE concert" in s
    assert s.index("CREATE TABLE singer") < s.index("CREATE TABLE concert")
    assert "/*" not in s


def test_schema_skips_sqlite_internal_tables(tmp_path):
    p = tmp_path / "auto.sqlite"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT, x TEXT)")
    con.execute("INSERT INTO t (x) VALUES ('a')")
    con.commit()
    con.close()
    s = serialize_schema(p)
    assert "sqlite_sequence" not in s
    assert "CREATE TABLE t" in s


def test_schema_sample_rows(db):
    s = serialize_schema(db, sample_rows=2)
    assert "/*\n2 example rows from singer:" in s
    assert "/*\n2 example rows from concert:" in s
    singer_block = s.split("example rows from singer:")[1].split("*/")[0].strip().splitlines()
    assert singer_block[0].split("\t") == ["id", "name", "age", "country"]
    assert len(singer_block) == 1 + 2  # header + exactly 2 rows


def test_schema_sample_rows_bad_utf8_and_long_values(tmp_path):
    p = tmp_path / "odd.sqlite"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE t (a TEXT, b BLOB)")
    con.execute("INSERT INTO t VALUES (CAST(X'4AE96E' AS TEXT), X'00FF')")
    con.execute("INSERT INTO t VALUES (?, NULL)", ("x" * 500,))
    con.commit()
    con.close()
    s = serialize_schema(p, sample_rows=3)
    assert "J�n" in s  # replacement character, no crash
    assert "<blob>" in s
    assert "x" * 500 not in s and "..." in s
    assert "\nNULL" in s or "\tNULL" in s


def test_schema_does_not_modify_db(db):
    before = db.read_bytes()
    serialize_schema(db, sample_rows=3)
    assert db.read_bytes() == before


# pick_few_shot


def test_few_shot_deterministic():
    train = [ex(f"t{i}", db_id=f"db{i % 4}") for i in range(40)]
    a = [e.id for e in pick_few_shot(train, k=3, seed=42)]
    b = [e.id for e in pick_few_shot(train, k=3, seed=42)]
    c = [e.id for e in pick_few_shot(train, k=3, seed=7)]
    assert a == b and len(a) == 3 and len(set(a)) == 3
    assert a != c


def test_few_shot_exclude_db():
    train = [ex(f"t{i}", db_id=f"db{i % 4}") for i in range(40)]
    for seed in range(20):
        assert all(e.db_id != "db1" for e in pick_few_shot(train, k=3, seed=seed, exclude_db="db1"))


def test_few_shot_k_zero():
    assert pick_few_shot([ex("t0")], k=0) == []


# build_messages


def test_messages_zero_shot_spider():
    m = build_messages(ex("q1"), "CREATE TABLE singer (id INT)", [])
    assert [x["role"] for x in m] == ["system", "user"]
    assert m[0]["content"] == SYSTEM_PROMPT
    assert "CREATE TABLE singer (id INT)" in m[1]["content"]
    assert "question q1?" in m[1]["content"]
    assert "Evidence" not in m[1]["content"]


def test_messages_bird_evidence_and_shots():
    shot = ex("t0", gold="SELECT count(*) FROM singer")
    m = build_messages(ex("b1", benchmark="bird", evidence="adult means age >= 18"), "SCHEMA_B",
                       [(shot, "SCHEMA_S")])
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert "SCHEMA_S" in m[1]["content"] and "question t0?" in m[1]["content"]
    assert m[2]["content"] == "```sql\nSELECT count(*) FROM singer\n```"
    assert "SCHEMA_B" in m[3]["content"]
    assert "Evidence: adult means age >= 18" in m[3]["content"]


# extract_sql (review focus 2)


@pytest.mark.parametrize("text,want", [
    ("Here is the query:\n```sql\nSELECT name FROM singer;\n```\nThis returns names.", "SELECT name FROM singer"),
    ("SELECT 1; SELECT 2", "SELECT 1"),
    ("I cannot answer", ""),
    ("```sql\nSELECT 1\n```", "SELECT 1"),
    ("", ""),
    ("```sql\nSELECT a FROM t WHERE b = 'x;y';\n```", "SELECT a FROM t WHERE b = 'x;y'"),
    ("```sql\nSELECT a FROM t WHERE b = 1", "SELECT a FROM t WHERE b = 1"),  # cut off by max_new_tokens
    ("```SQLite\nselect 1\n```", "select 1"),
    ("```\nSELECT 2\n```", "SELECT 2"),
    ("Sure.\nWITH x AS (SELECT 1) SELECT * FROM x;\nDone.", "WITH x AS (SELECT 1) SELECT * FROM x"),
    ("The answer: SELECT name FROM singer", "SELECT name FROM singer"),
    ("I would select the oldest singer.", ""),
    ("```sql\n\n```", ""),
])
def test_extract_sql_cases(text, want):
    assert extract_sql(text) == want


# infer.hf helpers (the GPU part runs on Colab only)


def test_batches_by_length_cover_all_longest_first():
    lengths = [5, 50, 10, 40, 30]
    bs = batches_by_length(lengths, 2)
    assert sorted(i for b in bs for i in b) == [0, 1, 2, 3, 4]
    assert bs[0] == [1, 3] and all(len(b) <= 2 for b in bs)


def test_prompt_token_stats():
    s = prompt_token_stats([100, 200, 300, 9000], limit=8192)
    assert s["n_prompts"] == 4 and s["max_prompt_tokens"] == 9000 and s["n_over_limit"] == 1
    assert s["mean_prompt_tokens"] == pytest.approx(2400.0)


# infer.runner


def test_predict_resumes_and_skips_broken_last_line(tmp_path):
    out = tmp_path / "predictions.jsonl"
    out.write_text(json.dumps({"id": "a", "raw": "```sql\nSELECT 1\n```", "pred_sql": "SELECT 1"}) + "\n{\"id\": \"b\", \"ra")
    calls = []

    def fake_generate(batch):
        calls.append(len(batch))
        return [f"SELECT {m[-1]['content']}" for m in batch]

    msgs = [[{"role": "user", "content": str(i)}] for i in range(5)]
    got = predict(["a", "b", "c", "d", "e"], msgs, fake_generate, out, chunk_size=2)
    assert calls == [2, 2]  # 'a' was done, 'b' to 'e' generated in chunks of 2
    assert got["a"]["pred_sql"] == "SELECT 1" and got["c"]["pred_sql"] == "SELECT 2"
    lines = [json.loads(x) for x in out.read_text().splitlines() if x.strip().endswith("}")]
    assert sorted(r["id"] for r in lines) == ["a", "b", "c", "d", "e"]
    again = predict(["a", "b", "c", "d", "e"], msgs, fake_generate, out, chunk_size=2)
    assert calls == [2, 2] and again == got  # nothing left to do


def test_predict_rejects_wrong_output_count(tmp_path):
    with pytest.raises(ValueError):
        predict(["a", "b"], [[], []], lambda batch: ["x"], tmp_path / "p.jsonl")


# harness.agreement


def test_official_skip_reason():
    assert official_skip_reason({"gold_error": "timeout after 120.0s", "pred_error": None}) == "gold error"
    assert official_skip_reason({"gold_error": None, "pred_error": "timeout after 30.0s"}) == "prediction timed out"
    assert official_skip_reason({"gold_error": None, "pred_error": "DatabaseError: not authorized"}) == "refused by sandbox"
    assert official_skip_reason({"gold_error": None, "pred_error": "OperationalError: attempt to write a readonly database"}) == "refused by sandbox"
    assert official_skip_reason({"gold_error": None, "pred_error": "OperationalError: no such column: x"}) is None
    assert official_skip_reason({"gold_error": None, "pred_error": "empty prediction"}) == "no prediction"


def test_agreement_counts_and_lists_disagreements():
    records = [
        {"id": "a", "correct": True, "pred_error": None, "gold_error": None},
        {"id": "b", "correct": False, "pred_error": None, "gold_error": None},
        {"id": "c", "correct": False, "pred_error": None, "gold_error": "timeout after 120.0s"},
        {"id": "d", "correct": True, "pred_error": None, "gold_error": None},
    ]
    official = {"a": True, "b": True, "c": None, "d": True}
    r = agreement(records, official)
    assert r["n_compared"] == 3 and r["n_agree"] == 2 and r["n_skipped"] == 1
    assert r["agreement"] == pytest.approx(2 / 3)
    assert r["disagreements"] == [{"id": "b", "ours": False, "official": True, "pred_error": None}]
    assert r["skipped"] == [{"id": "c", "reason": "gold error"}]
