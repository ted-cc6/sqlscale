"""Result comparison rules.

``results_match`` is Binjie's core (M0); ``gold_has_order_by`` decides when Spider compares row order.
"""

from __future__ import annotations

import re
from collections import Counter

_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


def _top_level_text(sql: str) -> str:
    """Return ``sql`` with string literals, quoted names, comments and anything inside
    parentheses blanked out, so only top level keywords remain visible."""
    out = []
    i, n, depth = 0, len(sql), 0
    while i < n:
        ch = sql[i]
        if ch in "'\"`[":
            close = "]" if ch == "[" else ch
            j = i + 1
            while j < n:
                if sql[j] == close:
                    if close != "]" and j + 1 < n and sql[j + 1] == close:  # doubled quote escape
                        j += 2
                        continue
                    break
                j += 1
            out.append(" " * (j - i + 1))
            i = j + 1
            continue
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            j = n if j == -1 else j
            out.append(" " * (j - i))
            i = j
            continue
        if sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            j = n if j == -1 else j + 2
            out.append(" " * (j - i))
            i = j
            continue
        if ch == "(":
            depth += 1
            out.append(" ")
        elif ch == ")":
            depth = max(depth - 1, 0)
            out.append(" ")
        else:
            out.append(ch if depth == 0 else " ")
        i += 1
    return "".join(out)


def gold_has_order_by(sql: str) -> bool:
    """True if ``sql`` has an ORDER BY at the top level (not in a subquery, string or comment).

    Spider compares row order only when the gold query orders its output.
    """
    return bool(_ORDER_BY.search(_top_level_text(sql)))


def results_match(pred: list[tuple], gold: list[tuple], order_matters: bool, ignore_duplicates: bool = False) -> bool:
    """True if the predicted rows count as the same result as the gold rows.

    order_matters=True: same rows in the same order.
    order_matters=False: same rows in any order; duplicates count (multiset) unless
    ignore_duplicates=True, then compare as sets (BIRD rule).
    """
    if ignore_duplicates:
        return set(pred) == set(gold)
    elif order_matters:
        return pred == gold
    else:
        return Counter(pred) == Counter(gold)
