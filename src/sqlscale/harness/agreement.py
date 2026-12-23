"""Compare our harness with the official Spider and BIRD scripts, example by example.

The official scripts open databases read write and cannot stop a slow query, so the notebook runs them on local
copies and skips the examples where that would be unsafe or hang (see ``official_skip_reason``).
"""

from __future__ import annotations


def official_skip_reason(rec: dict) -> str | None:
    """Why an example should not be sent to the official script, or ``None`` if it is safe to run."""
    if rec.get("gold_error"):
        return "gold error"
    err = rec.get("pred_error") or ""
    if err in ("empty prediction", "missing prediction"):
        return "no prediction"  # the official Spider parser crashes on an empty string
    if err.startswith("timeout"):
        return "prediction timed out"
    if "not authorized" in err or "readonly" in err:
        return "refused by sandbox"
    return None


def agreement(records: list[dict], official: dict[str, bool | None]) -> dict:
    """Per example agreement between our ``correct`` flag and the official verdict.

    ``records`` are rows of our ``scores.jsonl``; ``official`` maps id to the official verdict, or ``None`` when the
    example was skipped. Every disagreement and every skip is listed.
    """
    compared, disagreements, skipped = 0, [], []
    for r in records:
        verdict = official.get(r["id"])
        if verdict is None:
            skipped.append({"id": r["id"], "reason": official_skip_reason(r) or "not checked"})
            continue
        compared += 1
        if bool(verdict) != bool(r["correct"]):
            disagreements.append(
                {"id": r["id"], "ours": bool(r["correct"]), "official": bool(verdict), "pred_error": r.get("pred_error")}
            )
    n_agree = compared - len(disagreements)
    return {
        "n_compared": compared,
        "n_agree": n_agree,
        "n_skipped": len(skipped),
        "agreement": n_agree / compared if compared else 0.0,
        "disagreements": disagreements,
        "skipped": skipped,
    }
