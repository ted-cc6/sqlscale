"""Turn a SQLite database into the schema text the model sees.

Format (Rajkumar et al. 2022, "CreateTable + SelectRow"): the original ``CREATE TABLE`` statement of every table, in
the order the tables appear in ``sqlite_master``, optionally followed by a few example rows in a comment block:

    CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, ...)
    /*
    3 example rows from singer:
    id	name	age	country
    1	Ana	25	France
    ...
    */

Why ``CREATE TABLE``: it is the text code models saw most during pretraining, and it carries types, primary keys and
foreign keys without any extra format to learn. Example rows show the value format (``'France'`` vs ``'FR'``, date
formats), which matters most on BIRD.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

MAX_CELL_CHARS = 60  # long text cells (BIRD has paragraphs) are cut so the prompt stays bounded


def _cell(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bytes):
        return "<blob>"
    s = str(v).replace("\t", " ").replace("\r", " ").replace("\n", " ")
    return s if len(s) <= MAX_CELL_CHARS else s[: MAX_CELL_CHARS - 3] + "..."


def serialize_schema(db_path: Path, sample_rows: int = 0) -> str:
    """Schema text for one database: original DDL per table, plus ``sample_rows`` example rows per table if > 0.

    Opens the file read only. Internal ``sqlite_*`` tables are skipped. Text that is not valid UTF 8 is decoded with
    replacement characters.
    """
    con = sqlite3.connect(Path(db_path).absolute().as_uri() + "?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        tables = con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' "
            "ORDER BY rowid"
        ).fetchall()
        parts = []
        for name, ddl in tables:
            block = ddl.strip()
            if sample_rows > 0:
                cur = con.execute(f'SELECT * FROM "{name.replace(chr(34), chr(34) * 2)}" LIMIT {int(sample_rows)}')
                header = [d[0] for d in cur.description]
                rows = cur.fetchall()
                lines = ["\t".join(header)] + ["\t".join(_cell(v) for v in r) for r in rows]
                block += f"\n/*\n{len(rows)} example rows from {name}:\n" + "\n".join(lines) + "\n*/"
            parts.append(block)
        return "\n\n".join(parts)
    finally:
        con.close()
