"""Sandboxed SQL execution on SQLite files (Binjie's core, M0).

Three layers keep a model's query from doing harm:

1. read only file (``mode=ro``): any write to the database fails;
2. authorizer: ``ATTACH``/``DETACH`` and ``PRAGMA`` with a value are refused (read only mode
   alone still lets ``ATTACH`` create a new file);
3. progress handler: the query is stopped after ``timeout_s`` seconds.

Python's ``sqlite3`` also refuses more than one statement per call.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExecResult:
    ok: bool  # True if the query ran to completion
    rows: list[tuple] | None  # result rows (None when ok is False)
    error: str | None  # error message (None when ok is True)
    truncated: bool  # True if there were more than max_rows rows
    elapsed_s: float  # wall time in seconds


def _authorizer(action, arg1, arg2, db_name, trigger):
    """Called by SQLite for every action in the parsed query, before it runs."""
    if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_PRAGMA and arg2 is not None:  # "PRAGMA x = value" is a write
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def execute_sql(db_path: Path, sql: str, timeout_s: float = 30.0, max_rows: int = 10_000) -> ExecResult:
    """Run one SQL query on a SQLite file, safely.

    Read only, writes and ATTACH refused, time limited, row limited, never raises.
    Text that is not valid UTF 8 is decoded with replacement characters.
    """
    start = time.perf_counter()
    timed_out = False
    connect = None

    def progress_handler():
        nonlocal timed_out
        if time.perf_counter() - start > timeout_s:
            timed_out = True
            return 1  # nonzero tells SQLite to stop the query
        return 0

    try:
        db_uri = Path(db_path).absolute().as_uri() + "?mode=ro"  # layer 1: read only file
        connect = sqlite3.connect(db_uri, uri=True)
        connect.text_factory = lambda b: b.decode("utf-8", errors="replace")
        connect.set_authorizer(_authorizer)  # layer 2: no ATTACH, no PRAGMA writes
        connect.set_progress_handler(progress_handler, 1000)  # layer 3: time limit

        cursor = connect.execute(sql)  # one statement only, sqlite3 enforces it
        rows = cursor.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        return ExecResult(
            ok=True, rows=rows[:max_rows], error=None, truncated=truncated, elapsed_s=time.perf_counter() - start
        )

    except Exception as e:
        error = f"timeout after {timeout_s}s" if timed_out else f"{type(e).__name__}: {e}"
        return ExecResult(ok=False, rows=None, error=error, truncated=False, elapsed_s=time.perf_counter() - start)

    finally:
        if connect is not None:
            connect.close()
