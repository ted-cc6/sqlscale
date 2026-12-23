"""Greedy batched generation with transformers (runs on a Colab GPU).

Design choices:

* Greedy decoding (``do_sample=False``) so a run is deterministic and comparable across models. Qwen's
  ``generation_config`` turns on sampling and a repetition penalty of 1.05; both are switched off here explicitly.
* Left padding: in a batch, every prompt must end at the same position so generation starts right after it.
* Batches are formed by prompt length, longest first, so padding is small and an out of memory error shows up in the
  first batch instead of after an hour.
* Prompts longer than ``MAX_PROMPT_TOKENS`` are counted and logged, never truncated (cutting the schema would make the
  question unanswerable and hide the problem).
"""

from __future__ import annotations

import logging
import statistics

log = logging.getLogger(__name__)

MAX_PROMPT_TOKENS = 8192
_loaded: dict = {}  # one model at a time: {model_id: (model, tokenizer)}


def batches_by_length(lengths: list[int], batch_size: int) -> list[list[int]]:
    """Indices grouped into batches of similar length, longest first."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


def prompt_token_stats(lengths: list[int], limit: int = MAX_PROMPT_TOKENS) -> dict:
    s = sorted(lengths)
    return {
        "n_prompts": len(s),
        "mean_prompt_tokens": statistics.fmean(s) if s else 0.0,
        "p50_prompt_tokens": s[len(s) // 2] if s else 0,
        "p95_prompt_tokens": s[min(len(s) - 1, int(0.95 * len(s)))] if s else 0,
        "max_prompt_tokens": s[-1] if s else 0,
        "n_over_limit": sum(x > limit for x in s),
    }


def load(model_id: str):
    """Load a model and tokenizer once; loading a different model frees the previous one."""
    if model_id in _loaded:
        return _loaded[model_id]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _loaded.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16  # T4 has no bf16
        device = "cuda"
    else:
        dtype, device = torch.float32, "cpu"
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    _loaded[model_id] = (model, tok)
    return model, tok


def generate(
    model_id: str,
    messages: list[list[dict]],
    batch_size: int = 16,
    max_new_tokens: int = 256,
    stats: dict | None = None,
) -> list[str]:
    """Greedy completions for a list of chat conversations, in input order.

    If ``stats`` is a dict, prompt token statistics are written into it (for MLflow).
    """
    import torch

    model, tok = load(model_id)
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
    lengths = [len(tok(t, add_special_tokens=False).input_ids) for t in texts]
    s = prompt_token_stats(lengths)
    log.info("prompt tokens: %s", s)
    if s["n_over_limit"]:
        log.warning("%d prompts are longer than %d tokens (kept, not truncated)", s["n_over_limit"], MAX_PROMPT_TOKENS)
    if stats is not None:
        stats.update(s)

    out: list[str | None] = [None] * len(texts)
    for batch in batches_by_length(lengths, batch_size):
        enc = tok([texts[i] for i in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        new_tokens = gen[:, enc["input_ids"].shape[1] :]
        for i, text in zip(batch, tok.batch_decode(new_tokens, skip_special_tokens=True)):
            out[i] = text
    return out  # type: ignore[return-value]
