"""The one record type every benchmark is loaded into."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Benchmark = Literal["spider", "bird"]


@dataclass(frozen=True)
class Example:
    """One text to SQL item: a question, its gold SQL and the database it runs on.

    ``difficulty`` uses each benchmark's own labels (Spider: easy, medium, hard, extra;
    BIRD: simple, moderate, challenging). ``evidence`` is BIRD's domain knowledge hint
    and is ``None`` for Spider.
    """

    id: str
    benchmark: Benchmark
    db_id: str
    question: str
    gold_sql: str
    db_path: Path
    difficulty: str | None
    evidence: str | None
