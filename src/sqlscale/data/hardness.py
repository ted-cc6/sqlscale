"""Spider hardness levels (easy, medium, hard, extra).

Vendored from the official Spider evaluation script, ``evaluation.py`` in
https://github.com/taoyds/spider (Apache License 2.0, Copyright Tao Yu et al.).
The counting logic is kept as in the original, including its quirks, so our labels
match the ones used in published Spider results. It works on the parsed ``sql`` field
that ships with every Spider example, so no SQL parser is needed.
"""

from __future__ import annotations

from typing import Any

WHERE_OPS = ("not", "between", "=", ">", "<", ">=", "<=", "!=", "in", "like", "is", "exists")
AGG_OPS = ("none", "max", "min", "count", "sum", "avg")

Sql = dict[str, Any]


def _has_agg(unit: Any) -> bool:
    return unit[0] != AGG_OPS.index("none")


def _count_agg(units: list[Any]) -> int:
    return len([u for u in units if _has_agg(u)])


def _nested_sql(sql: Sql) -> list[Sql]:
    nested = []
    for cond_unit in sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]:
        if isinstance(cond_unit[3], dict):
            nested.append(cond_unit[3])
        if isinstance(cond_unit[4], dict):
            nested.append(cond_unit[4])
    for key in ("intersect", "except", "union"):
        if sql[key] is not None:
            nested.append(sql[key])
    return nested


def _count_component1(sql: Sql) -> int:
    count = 0
    if len(sql["where"]) > 0:
        count += 1
    if len(sql["groupBy"]) > 0:
        count += 1
    if len(sql["orderBy"]) > 0:
        count += 1
    if sql["limit"] is not None:
        count += 1
    if len(sql["from"]["table_units"]) > 0:  # joins
        count += len(sql["from"]["table_units"]) - 1

    and_or = sql["from"]["conds"][1::2] + sql["where"][1::2] + sql["having"][1::2]
    count += len([tok for tok in and_or if tok == "or"])
    cond_units = sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]
    count += len([c for c in cond_units if c[1] == WHERE_OPS.index("like")])
    return count


def _count_component2(sql: Sql) -> int:
    return len(_nested_sql(sql))


def _count_others(sql: Sql) -> int:
    count = 0
    agg_count = _count_agg(sql["select"][1])
    agg_count += _count_agg(sql["where"][::2])
    agg_count += _count_agg(sql["groupBy"])
    if len(sql["orderBy"]) > 0:
        agg_count += _count_agg(
            [u[1] for u in sql["orderBy"][1] if u[1]] + [u[2] for u in sql["orderBy"][1] if u[2]]
        )
    agg_count += _count_agg(sql["having"])
    if agg_count > 1:
        count += 1
    if len(sql["select"][1]) > 1:
        count += 1
    if len(sql["where"]) > 1:
        count += 1
    if len(sql["groupBy"]) > 1:
        count += 1
    return count


def spider_hardness(sql: Sql) -> str:
    """Return easy, medium, hard or extra for a parsed Spider ``sql`` dict."""
    c1 = _count_component1(sql)
    c2 = _count_component2(sql)
    others = _count_others(sql)

    if c1 <= 1 and others == 0 and c2 == 0:
        return "easy"
    if (others <= 2 and c1 <= 1 and c2 == 0) or (c1 <= 2 and others < 2 and c2 == 0):
        return "medium"
    if (
        (others > 2 and c1 <= 2 and c2 == 0)
        or (2 < c1 <= 3 and others <= 2 and c2 == 0)
        or (c1 <= 1 and others == 0 and c2 <= 1)
    ):
        return "hard"
    return "extra"
