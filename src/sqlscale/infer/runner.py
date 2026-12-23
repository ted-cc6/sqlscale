"""Resumable prediction loop: generate in chunks and append each chunk to a JSONL file.

If Colab disconnects, rerunning picks up where it stopped. A half written last line (the crash happened mid write) is
ignored and that example is generated again.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from sqlscale.prompts.build import extract_sql


def _read_done(path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[rec["id"]] = rec
    return done


def predict(
    ids: list[str],
    messages: list[list[dict]],
    generate_fn: Callable[[list[list[dict]]], list[str]],
    out_path: Path,
    chunk_size: int = 256,
) -> dict[str, dict]:
    """Predictions for every id as ``{id: {"id", "raw", "pred_sql"}}``, generating only the missing ones."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _read_done(out_path)
    todo = [(i, m) for i, m in zip(ids, messages) if i not in done]
    # Start on a fresh line if the file ends with a broken record.
    if out_path.exists() and out_path.stat().st_size and not out_path.read_bytes().endswith(b"\n"):
        with out_path.open("a", encoding="utf-8") as f:
            f.write("\n")
    for start in range(0, len(todo), chunk_size):
        chunk = todo[start : start + chunk_size]
        raws = generate_fn([m for _, m in chunk])
        if len(raws) != len(chunk):
            raise ValueError(f"generate_fn returned {len(raws)} outputs for {len(chunk)} prompts")
        with out_path.open("a", encoding="utf-8") as f:
            for (i, _), raw in zip(chunk, raws):
                rec = {"id": i, "raw": raw, "pred_sql": extract_sql(raw)}
                done[i] = rec
                f.write(json.dumps(rec) + "\n")
    return {i: done[i] for i in ids}
