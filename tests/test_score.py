"""Tests for scoring and the evaluation report (Task 4)."""

import json

import pytest

from sqlscale.data import Example
from sqlscale.harness.score import EvalReport, evaluate, score_example


def ex(db, id, gold, benchmark="spider", difficulty="easy"):
    return Example(id=id, benchmark=benchmark, db_id="fixture", question="q", gold_sql=gold, db_path=db,
                   difficulty=difficulty, evidence=None)


COUNT = "SELECT count(*) FROM singer"
FRANCE = "SELECT name FROM singer WHERE country = 'France'"


def test_perfect_predictions(db, tmp_path):
    exs = [ex(db, "a", COUNT), ex(db, "b", FRANCE)]
    r = evaluate(exs, {"a": COUNT, "b": FRANCE}, tmp_path)
    assert isinstance(r, EvalReport)
    assert r.n == 2 and r.ex == 1.0 and r.valid_rate == 1.0


def test_one_wrong_of_two(db, tmp_path):
    exs = [ex(db, "a", COUNT), ex(db, "b", FRANCE)]
    r = evaluate(exs, {"a": COUNT, "b": "SELECT name FROM singer"}, tmp_path)
    assert r.ex == 0.5 and r.valid_rate == 1.0


def test_missing_prediction_counts_wrong(db, tmp_path):
    exs = [ex(db, "a", COUNT), ex(db, "b", FRANCE)]
    r = evaluate(exs, {"a": COUNT}, tmp_path)
    assert r.ex == 0.5 and r.n_missing == 1 and r.valid_rate == 0.5


def test_gold_error_reported(db, tmp_path):
    exs = [ex(db, "a", COUNT), ex(db, "b", "SELECT * FROM nope")]
    r = evaluate(exs, {"a": COUNT, "b": "SELECT * FROM nope"}, tmp_path)
    assert r.n == 2 and r.ex == 0.5 and r.n_gold_error == 1
    rec = score_example(exs[1], "SELECT * FROM nope")
    assert rec["gold_error"] and not rec["correct"]


def test_by_difficulty_keys_match_labels(db, tmp_path):
    exs = [ex(db, "a", COUNT, difficulty="easy"), ex(db, "b", FRANCE, difficulty="hard"),
           ex(db, "c", COUNT, difficulty="hard")]
    r = evaluate(exs, {"a": COUNT, "b": FRANCE, "c": "SELECT 1"}, tmp_path)
    assert set(r.by_difficulty) == {"easy", "hard"}
    assert r.by_difficulty["easy"] == 1.0 and r.by_difficulty["hard"] == 0.5


def test_empty_prediction_is_invalid(db):
    # gold returns no rows; an empty prediction must not "match" it
    rec = score_example(ex(db, "a", "SELECT name FROM singer WHERE age > 100"), "   ")
    assert not rec["valid"] and not rec["correct"] and rec["pred_error"]


def test_prediction_error_is_invalid(db):
    rec = score_example(ex(db, "a", COUNT), "DROP TABLE singer")
    assert not rec["valid"] and not rec["correct"] and "readonly" in rec["pred_error"]


def test_spider_order_by_respected(db):
    gold = "SELECT name FROM singer ORDER BY age"
    assert score_example(ex(db, "a", gold), gold)["correct"]
    assert not score_example(ex(db, "a", gold), "SELECT name FROM singer ORDER BY age DESC")["correct"]
    assert score_example(ex(db, "a", "SELECT name FROM singer"), "SELECT name FROM singer ORDER BY age")["correct"]


def test_bird_set_rule(db):
    gold = "SELECT country FROM singer"
    pred = "SELECT DISTINCT country FROM singer ORDER BY country"
    assert score_example(ex(db, "a", gold, benchmark="bird", difficulty="simple"), pred)["correct"]
    assert not score_example(ex(db, "a", gold), pred)["correct"]  # Spider counts duplicates


def test_truncation_flagged(db, tmp_path):
    q = "SELECT * FROM singer, concert"
    rec = score_example(ex(db, "a", q), q, max_rows=3)
    assert rec["truncated"]
    r = evaluate([ex(db, "a", q), ex(db, "b", COUNT)], {"a": q, "b": COUNT}, tmp_path, max_rows=3)
    assert r.n_truncated == 1


def test_record_fields(db):
    rec = score_example(ex(db, "a", COUNT, difficulty="medium"), COUNT)
    assert {"id", "correct", "valid", "pred_error", "gold_error", "difficulty", "truncated"} <= set(rec)
    assert rec["id"] == "a" and rec["difficulty"] == "medium" and rec["pred_error"] is None


def test_files_written(db, tmp_path):
    exs = [ex(db, "a", COUNT), ex(db, "b", FRANCE)]
    evaluate(exs, {"a": COUNT}, tmp_path / "out")
    lines = (tmp_path / "out" / "scores.jsonl").read_text().splitlines()
    assert [json.loads(x)["id"] for x in lines] == ["a", "b"]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["n"] == 2 and summary["ex"] == pytest.approx(0.5) and summary["n_missing"] == 1
