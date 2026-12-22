"""BIRD dev loader (Li et al., 2023). BIRD is evaluation only in SQLScale; we never train on it.

Expected layout under ``root`` (the folder unpacked from the official ``dev.zip``, with the
inner ``dev_databases.zip`` also unpacked)::

    dev.json
    dev_databases/<db_id>/<db_id>.sqlite
"""

from __future__ import annotations

import json
from pathlib import Path

from sqlscale.data.types import Example


def load_bird_dev(root: Path) -> list[Example]:
    """Load BIRD dev (1,534 items). Ids are ``bird-dev-{question_id}``."""
    root = Path(root)
    rows = json.loads((root / "dev.json").read_text(encoding="utf-8"))
    examples = []
    for row in rows:
        db_id = row["db_id"]
        evidence = (row.get("evidence") or "").strip() or None
        examples.append(
            Example(
                id=f"bird-dev-{row['question_id']}",
                benchmark="bird",
                db_id=db_id,
                question=row["question"],
                gold_sql=row["SQL"],
                db_path=root / "dev_databases" / db_id / f"{db_id}.sqlite",
                difficulty=row.get("difficulty"),
                evidence=evidence,
            )
        )
    return examples
