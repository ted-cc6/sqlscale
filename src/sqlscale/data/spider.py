"""Spider loader (Yu et al., 2018).

Expected layout under ``root`` (the folder unpacked from the official ``spider_data.zip``)::

    train_spider.json  train_others.json  dev.json
    database/<db_id>/<db_id>.sqlite
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from sqlscale.data.hardness import spider_hardness
from sqlscale.data.types import Example

SPLIT_FILES = {
    "train": ("train_spider.json", "train_others.json"),
    "dev": ("dev.json",),
}


def load_spider(root: Path, split: Literal["train", "dev"]) -> list[Example]:
    """Load a Spider split as ``Example`` records.

    Train is ``train_spider.json`` followed by ``train_others.json`` (8,659 items in the
    official release). Ids are ``spider-{split}-{index}`` in that order.
    """
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown Spider split {split!r}; use 'train' or 'dev'")
    root = Path(root)
    rows: list[dict] = []
    for name in SPLIT_FILES[split]:
        rows.extend(json.loads((root / name).read_text(encoding="utf-8")))

    examples = []
    for i, row in enumerate(rows):
        db_id = row["db_id"]
        examples.append(
            Example(
                id=f"spider-{split}-{i}",
                benchmark="spider",
                db_id=db_id,
                question=row["question"],
                gold_sql=row["query"],
                db_path=root / "database" / db_id / f"{db_id}.sqlite",
                difficulty=spider_hardness(row["sql"]) if "sql" in row else None,
                evidence=None,
            )
        )
    return examples
