"""Tiny databases and benchmark files for tests. No real benchmark data is needed in CI."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path


def make_fixture_db(path: Path) -> Path:
    """Two tables, 5 rows each; one singer name holds bytes that are not valid UTF 8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, country TEXT);
        CREATE TABLE concert (id INTEGER PRIMARY KEY, singer_id INTEGER REFERENCES singer(id), year INTEGER);
        INSERT INTO singer VALUES (1, 'Ana', 25, 'France'), (2, 'Ben', 32, 'France'),
                                  (3, 'Chen', 41, 'China'), (4, 'Dara', 29, 'Ireland');
        INSERT INTO singer VALUES (5, CAST(X'4AE96E' AS TEXT), 35, 'Peru');
        INSERT INTO concert VALUES (1, 1, 2014), (2, 2, 2014), (3, 3, 2015), (4, 1, 2016), (5, 5, 2016);
        """
    )
    con.commit()
    con.close()
    return path


# Parsed Spider "sql" dicts, in the format that ships in Spider's JSON files.
def _col(col_id: int, agg: int = 0) -> list:
    return [agg, col_id, False]


def _val(col_id: int, agg: int = 0) -> list:
    return [0, _col(col_id, agg), None]


def _sql(**overrides) -> dict:
    base = {
        "select": [False, [[0, _val(1)]]],
        "from": {"table_units": [["table_unit", 0]], "conds": []},
        "where": [],
        "groupBy": [],
        "having": [],
        "orderBy": [],
        "limit": None,
        "intersect": None,
        "union": None,
        "except": None,
    }
    base.update(overrides)
    return base


# SELECT count(*) FROM singer
SQL_EASY = _sql(select=[False, [[3, _val(0)]]])
# SELECT name FROM singer WHERE age > 30 ORDER BY age
SQL_MEDIUM = _sql(where=[[False, 3, _val(3), 30.0, None]], orderBy=["asc", [_val(3)]])
# SELECT name FROM singer WHERE age > (SELECT avg(age) FROM singer)
SQL_HARD = _sql(where=[[False, 3, _val(3), _sql(select=[False, [[5, _val(3)]]]), None]])
# medium query INTERSECT easy query
SQL_EXTRA = _sql(
    where=[[False, 3, _val(3), 30.0, None]], orderBy=["asc", [_val(3)]], intersect=SQL_EASY
)


def _spider_row(db_id: str, question: str, query: str, sql: dict) -> dict:
    return {"db_id": db_id, "question": question, "query": query, "sql": sql}


def make_spider_root(root: Path) -> Path:
    """A Spider style folder: train (2 + 1 rows), dev (3 rows), and the sqlite files."""
    root.mkdir(parents=True, exist_ok=True)
    train_spider = [
        _spider_row("concert_singer", "How many singers are there?", "SELECT count(*) FROM singer", SQL_EASY),
        _spider_row(
            "concert_singer",
            "Names of singers over 30, by age.",
            "SELECT name FROM singer WHERE age > 30 ORDER BY age",
            SQL_MEDIUM,
        ),
    ]
    train_others = [
        _spider_row("concert_singer", "How many singers?", "SELECT count(*) FROM singer", SQL_EASY),
    ]
    dev = [
        _spider_row("pets_1", "How many singers are there?", "SELECT count(*) FROM singer", SQL_EASY),
        _spider_row(
            "pets_1",
            "Singers older than average.",
            "SELECT name FROM singer WHERE age > (SELECT avg(age) FROM singer)",
            SQL_HARD,
        ),
        _spider_row("pets_1", "Older singers who also exist.", "SELECT name FROM singer", SQL_EXTRA),
    ]
    for name, rows in [("train_spider.json", train_spider), ("train_others.json", train_others), ("dev.json", dev)]:
        (root / name).write_text(json.dumps(rows), encoding="utf-8")
    for db_id in ("concert_singer", "pets_1"):
        make_fixture_db(root / "database" / db_id / f"{db_id}.sqlite")
    return root


def make_bird_root(root: Path) -> Path:
    """A BIRD dev style folder with 3 rows and the sqlite file."""
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "question_id": qid,
            "db_id": "music",
            "question": question,
            "evidence": evidence,
            "SQL": sql,
            "difficulty": difficulty,
        }
        for qid, question, evidence, sql, difficulty in [
            (0, "How many singers?", "singer refers to a row in singer", "SELECT count(*) FROM singer", "simple"),
            (1, "Oldest singer?", "oldest refers to MAX(age)", "SELECT name FROM singer ORDER BY age DESC LIMIT 1", "moderate"),
            (7, "Singers in 2014 concerts?", "", "SELECT DISTINCT s.name FROM singer s JOIN concert c ON s.id = c.singer_id WHERE c.year = 2014", "challenging"),
        ]
    ]
    (root / "dev.json").write_text(json.dumps(rows), encoding="utf-8")
    make_fixture_db(root / "dev_databases" / "music" / "music.sqlite")
    return root


def zip_folder(folder: Path, zip_path: Path, prefix: str, extra: dict[str, bytes] | None = None) -> Path:
    """Zip ``folder`` under ``prefix/``, plus optional extra members (used to mimic release archives)."""
    with zipfile.ZipFile(zip_path, "w") as zf:
        for p in folder.rglob("*"):
            if p.is_file():
                zf.write(p, f"{prefix}/{p.relative_to(folder).as_posix()}")
        for name, data in (extra or {}).items():
            zf.writestr(name, data)
    return zip_path
