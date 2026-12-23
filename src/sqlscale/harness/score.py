"""Score predictions against gold queries and write the evaluation report.

Rules (fixed in the v0.1 plan):

* Spider: multiset comparison, row order compared only when the gold query has a top level ORDER BY.
* BIRD: set comparison, order ignored (as in the official BIRD script).
* A prediction that is missing, empty, or fails to run is invalid and counts as wrong.
* A gold query that errors or times out stays in the denominator (counts as wrong) and is reported as
  ``gold_error``, never dropped.
* Results are fetched with a high row cap (``SCORING_MAX_ROWS``). If either side hits it, the example is
  flagged ``truncated``: the comparison only saw the first rows, so the report counts these separately.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from sqlscale.data import Example
from sqlscale.harness.compare import gold_has_order_by, results_match
from sqlscale.harness.execute import ExecResult, execute_sql

SCORING_MAX_ROWS = 200_000
MISSING = "missing prediction"
EMPTY = "empty prediction"


@dataclass
class EvalReport:
    n: int
    ex: float  # execution accuracy, all examples in the denominator
    valid_rate: float  # share of predictions that ran without error
    by_difficulty: dict[str, float]
    n_gold_error: int
    n_missing: int
    n_truncated: int = 0


def _score(
    ex: Example,
    pred_sql: str | None,
    gold: ExecResult,
    pred_timeout_s: float,
    max_rows: int,
) -> dict:
    rec = {
        "id": ex.id,
        "benchmark": ex.benchmark,
        "db_id": ex.db_id,
        "difficulty": ex.difficulty,
        "correct": False,
        "valid": False,
        "pred_error": None,
        "gold_error": None if gold.ok else gold.error,
        "truncated": gold.truncated,
        "pred_elapsed_s": None,
    }
    if pred_sql is None:
        rec["pred_error"] = MISSING
        return rec
    if not pred_sql.strip():
        rec["pred_error"] = EMPTY  # sqlite3 runs "" as a no-op with zero rows; that must not match
        return rec

    pred = execute_sql(ex.db_path, pred_sql, timeout_s=pred_timeout_s, max_rows=max_rows)
    rec["pred_elapsed_s"] = round(pred.elapsed_s, 4)
    rec["valid"] = pred.ok
    rec["pred_error"] = pred.error
    rec["truncated"] = gold.truncated or pred.truncated
    if pred.ok and gold.ok:
        if ex.benchmark == "bird":
            rec["correct"] = results_match(pred.rows, gold.rows, order_matters=False, ignore_duplicates=True)
        else:
            rec["correct"] = results_match(pred.rows, gold.rows, order_matters=gold_has_order_by(ex.gold_sql))
    return rec


def score_example(
    ex: Example,
    pred_sql: str | None,
    gold_timeout_s: float = 120.0,
    pred_timeout_s: float = 30.0,
    max_rows: int = SCORING_MAX_ROWS,
) -> dict:
    """Score one prediction. ``pred_sql=None`` means the prediction is missing."""
    gold = execute_sql(ex.db_path, ex.gold_sql, timeout_s=gold_timeout_s, max_rows=max_rows)
    return _score(ex, pred_sql, gold, pred_timeout_s, max_rows)


def evaluate(
    examples: list[Example],
    predictions: dict[str, str],
    out_dir: Path,
    gold_timeout_s: float = 120.0,
    pred_timeout_s: float = 30.0,
    max_rows: int = SCORING_MAX_ROWS,
) -> EvalReport:
    """Score every example, write ``scores.jsonl`` and ``summary.json`` to ``out_dir``, return the report.

    Gold results are cached per ``(db_path, gold_sql)`` for this call only.
    """
    gold_cache: dict[tuple[str, str], ExecResult] = {}
    records = []
    for ex in examples:
        key = (str(ex.db_path), ex.gold_sql)
        if key not in gold_cache:
            gold_cache[key] = execute_sql(ex.db_path, ex.gold_sql, timeout_s=gold_timeout_s, max_rows=max_rows)
        records.append(_score(ex, predictions.get(ex.id), gold_cache[key], pred_timeout_s, max_rows))

    n = len(records)
    groups: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        groups[r["difficulty"] or "unknown"].append(r["correct"])
    report = EvalReport(
        n=n,
        ex=sum(r["correct"] for r in records) / n if n else 0.0,
        valid_rate=sum(r["valid"] for r in records) / n if n else 0.0,
        by_difficulty={k: sum(v) / len(v) for k, v in groups.items()},
        n_gold_error=sum(r["gold_error"] is not None for r in records),
        n_missing=sum(r["pred_error"] == MISSING for r in records),
        n_truncated=sum(r["truncated"] for r in records),
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = asdict(report)
    summary["gold_errors"] = [{"id": r["id"], "error": r["gold_error"]} for r in records if r["gold_error"]]
    summary["truncated_ids"] = [r["id"] for r in records if r["truncated"]]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return report
