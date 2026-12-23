"""Few shot selection, chat messages and pulling the SQL out of a model's answer."""

from __future__ import annotations

import random
import re
import sqlite3

from sqlscale.data import Example

SYSTEM_PROMPT = "Write one SQLite query that answers the question. Return only SQL in a ```sql block."


def pick_few_shot(train: list[Example], k: int = 3, seed: int = 42, exclude_db: str | None = None) -> list[Example]:
    """``k`` random training examples, the same ones for the same seed. Skips ``exclude_db`` if given.

    One fixed set of shots is used for a whole run (not chosen per question), so runs are cheap to reproduce.
    Similarity based selection (DAIL-SQL) is a known improvement and out of scope for the baselines.
    """
    if k <= 0:
        return []
    pool = [e for e in train if e.db_id != exclude_db] if exclude_db else list(train)
    return random.Random(seed).sample(pool, k)


def _user_turn(ex: Example, schema: str) -> str:
    text = f"Database schema:\n{schema}\n\nQuestion: {ex.question}"
    if ex.evidence:
        text += f"\nEvidence: {ex.evidence}"
    return text


def build_messages(ex: Example, schema: str, shots: list[tuple[Example, str]]) -> list[dict]:
    """Chat messages for one question. Each shot is a (training example, its schema text) pair and becomes one
    user turn plus one assistant turn holding the gold SQL in a ```sql block, so the model copies that format."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot, shot_schema in shots:
        messages.append({"role": "user", "content": _user_turn(shot, shot_schema)})
        messages.append({"role": "assistant", "content": f"```sql\n{shot.gold_sql.strip()}\n```"})
    messages.append({"role": "user", "content": _user_turn(ex, schema)})
    return messages


_FENCE = re.compile(r"```[ \t]*(?:sqlite|sql)?[ \t]*\n(.*?)(?:```|\Z)", re.IGNORECASE | re.DOTALL)
_LINE_START = re.compile(r"^[ \t]*(SELECT|WITH)\b", re.IGNORECASE | re.MULTILINE)
_UPPER_SELECT = re.compile(r"\bSELECT\b")


def _first_statement(sql: str) -> str:
    """Text up to the first ``;`` that ends a complete statement (a ``;`` inside a string does not count)."""
    sql = sql.strip()
    for i, ch in enumerate(sql):
        if ch == ";" and sqlite3.complete_statement(sql[: i + 1]):
            return sql[:i].strip()
    return sql


def extract_sql(text: str) -> str:
    """The SQL the model meant, or ``""`` if there is none.

    1. The first fenced block (```sql, ```sqlite or bare ```); an unclosed block (cut off by the token limit)
       runs to the end of the text.
    2. Otherwise the text from the first line that starts with SELECT or WITH.
    3. Otherwise the text from the first upper case SELECT ("The answer: SELECT ...").
    In every case only the first statement is kept. Lower case "select" inside prose is not treated as SQL.
    """
    if not text:
        return ""
    m = _FENCE.search(text)
    if m:
        return _first_statement(m.group(1))
    m = _LINE_START.search(text) or _UPPER_SELECT.search(text)
    if m:
        return _first_statement(text[m.start():])
    return ""
