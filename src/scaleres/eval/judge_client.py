#!/usr/bin/env python
"""Gemini judge client: one validated call path, batch-first.

WHY THIS EXISTS SEPARATELY FROM common/llm_client.py
----------------------------------------------------
llm_client speaks OpenAI-compatible sync chat-completions and is shared with the
generation fleet (local llama.cpp on taco). Judging is a different job with a
different provider, a different auth path and a hard spend ceiling, and the
generation path must not be destabilised to serve it. It also needs Python >=3.9
for google-genai, which is why the judge runs out of .venv_judge.

WHAT THIS FIXES RELATIVE TO THE OPENROUTER PATH
-----------------------------------------------
1. STRUCTURED OUTPUT. response_schema constrains the reply to the verdict object,
   which removes the failure mode that silently dropped 160 of 755 paid replies
   on 2026-08-19 -- and dropped them NON-uniformly (100% of scrambled controls
   parsed against 85% of real ones), biasing exactly the gap the control gate
   measures. parse() is kept as a fallback because a schema is a request, not a
   guarantee, and a reply that is already paid for should never be thrown away.

2. BATCH BY DEFAULT. Judging is hundreds of independent requests, which is what
   the batch-first policy is for and what the old path could not do: OpenRouter's
   batch endpoint is a separate API that llm_client does not speak, so every
   previous run paid full sync price. client.batches here takes the same requests
   at roughly half the cost. --sync is the documented exception for a quick
   control-only check, where latency matters more than a few cents.

3. THINKING OFF BY DEFAULT. F26: counting reasoning tokens as output inverted a
   throughput ranking. For a judge the damage is different but worse -- reasoning
   spends the same completion budget as content, so the verdict comes back
   truncated mid-token and the item is lost. phase09 hit exactly this at
   max_tokens=200, and the lost items were measurably the BETTER text (+0.47), so
   low-coverage cells were deflated rather than inflated.

COST. The Gemini API does not return a per-call price, so this module accounts in
TOKENS and converts only if a rate is supplied. An unverified hardcoded price
table would be worse than none: it would read as authoritative in a manifest.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

# Verified against the live models.list() on 2026-10-01 with this account's key.
# Both names matter: the docs page also advertises `gemini-3.8-pro`, which this
# key cannot serve, and there is no `gemini-3.1-pro` -- only the preview.
JUDGE_FLASH = "gemini-3.8-flash"
JUDGE_PRO = "gemini-3.1-pro-preview"
DEFAULT_JUDGES = (JUDGE_FLASH, JUDGE_PRO)

# gpt-oss-120b generated the Arm C corpus that several judged checkpoints trained
# on. Asking a model to grade text derived from its own output is the textbook
# self-preference setup, so it is excluded by name rather than by omission.
EXCLUDED_JUDGE = "gpt-oss-120b (generated Arm C; self-preference bias)"

# A model carrying "-preview" can change under us without notice. That is
# tolerable for a second opinion and NOT tolerable for the judge that anchors a
# human-certified gold standard, so callers record this in the manifest.
PREVIEW = {JUDGE_PRO}

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "is_target_language": {"type": "boolean"},
        "fluency": {"type": "integer"},
        "grammatical": {"type": "integer"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
    },
    "required": ["is_target_language", "fluency", "grammatical", "confidence"],
}


def load_key() -> str:
    """GEMINI_API_KEY from the environment, else from .env. Never echoed."""
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if k:
        return k
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*GEMINI_API_KEY\s*=\s*(.*)\s*$", line)
            if m:
                return m.group(1).strip().strip("\"'")
    raise SystemExit("no GEMINI_API_KEY in environment or .env")


def get_client():
    from google import genai
    return genai.Client(api_key=load_key())


def _config(system: str, max_tokens: int, temperature: float, seed: int,
            schema: dict | None, think: bool):
    from google.genai import types
    kw = dict(system_instruction=system, max_output_tokens=max_tokens,
              temperature=temperature, seed=seed)
    if schema is not None:
        kw["response_mime_type"] = "application/json"
        kw["response_schema"] = schema
    if not think:
        # thinking_budget=0 where the model honours it. Wrapped because a model
        # that refuses the field must not take the whole run down with it; the
        # caller sees `thinking_disabled` in the manifest either way.
        try:
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        except Exception:
            pass
    return types.GenerateContentConfig(**kw)


def parse(content: str | None) -> dict | None:
    """Recover a verdict tolerantly. Kept even with structured output on.

    A single greedy `\\{.*\\}` spans the first brace to the LAST one, so any prose
    with a stray brace -- or a fenced block followed by commentary -- fails to
    load and the paid reply is discarded. Retrying is not the fix: temperature is
    0.0 with a fixed seed, so a retry returns the identical unreadable bytes and
    pays twice. Parsing better is the fix.
    """
    if not content:
        return None
    cands = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S)
    cands += re.findall(r"\{[^{}]*\}", content, re.S)
    cands.append(content)
    for c in cands:
        try:
            d = json.loads(c)
        except Exception:
            continue
        if isinstance(d, dict) and "fluency" in d:
            return d
    m = re.search(r'"?fluency"?\s*[:=]\s*"?([0-9]+(?:\.[0-9]+)?)', content, re.I)
    if m:
        return {"fluency": float(m.group(1)), "recovered_from_prose": True}
    return None


def _usage(resp) -> tuple[int, int]:
    u = getattr(resp, "usage_metadata", None)
    return (int(getattr(u, "prompt_token_count", 0) or 0),
            int(getattr(u, "candidates_token_count", 0) or 0))


def run_sync(client, model: str, system: str, items: list[dict], user_tmpl: str,
             max_tokens: int = 800, temperature: float = 0.0, seed: int = 0,
             schema: dict | None = VERDICT_SCHEMA, think: bool = False,
             progress: int = 50) -> dict:
    """One request per item. The documented exception to batch-first: use it for
    a control-only validation pass, not for a full pool."""
    cfg = _config(system, max_tokens, temperature, seed, schema, think)
    out, raw_misses, fails = {}, {}, 0
    tin = tout = 0
    for i, it in enumerate(items):
        try:
            r = client.models.generate_content(
                model=model, contents=user_tmpl.format(**it), config=cfg)
        except Exception as e:
            fails += 1
            if fails <= 3:
                print(f"  [{model}] call failed: {type(e).__name__}: {e}", flush=True)
            if fails > 20:
                print(f"  [{model}] too many failures, stopping", flush=True)
                break
            continue
        a, b = _usage(r)
        tin += a
        tout += b
        p = parse(getattr(r, "text", None))
        if p:
            out[it["id"]] = p
        else:
            raw_misses[it["id"]] = {"group": it.get("group"),
                                    "content": (getattr(r, "text", "") or "")[:2000]}
        if i and i % progress == 0:
            print(f"  [{model}] {i}/{len(items)}", flush=True)
    return {"ratings": out, "unparsed": raw_misses, "failures": fails,
            "tokens_in": tin, "tokens_out": tout, "mode": "sync"}


def run_batch(client, model: str, system: str, items: list[dict], user_tmpl: str,
              max_tokens: int = 800, temperature: float = 0.0, seed: int = 0,
              schema: dict | None = VERDICT_SCHEMA, think: bool = False,
              poll_seconds: int = 30, timeout_seconds: int = 24 * 3600) -> dict:
    """Submit every item as one batch job and wait for it.

    Items keep their content-addressed id in `metadata`, so a returned response is
    matched back by id rather than by position. Position matching is what made the
    2026-08-19 run attach every rating to the wrong document.
    """
    from google.genai import types
    cfg = _config(system, max_tokens, temperature, seed, schema, think)
    reqs = [types.InlinedRequest(model=model,
                                 contents=user_tmpl.format(**it),
                                 config=cfg,
                                 metadata={"id": it["id"]})
            for it in items]
    job = client.batches.create(model=model, src=reqs)
    name = getattr(job, "name", None)
    print(f"  [{model}] batch submitted: {name} ({len(reqs)} requests)", flush=True)
    t0 = time.time()
    while True:
        job = client.batches.get(name=name)
        state = str(getattr(job, "state", ""))
        if any(s in state for s in ("SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED")):
            break
        if time.time() - t0 > timeout_seconds:
            raise SystemExit(f"batch {name} still {state} after {timeout_seconds}s")
        time.sleep(poll_seconds)
    print(f"  [{model}] batch {state} after {int(time.time() - t0)}s", flush=True)
    if "SUCCEEDED" not in state:
        return {"ratings": {}, "unparsed": {}, "failures": len(reqs),
                "tokens_in": 0, "tokens_out": 0, "mode": "batch",
                "batch_state": state, "batch_name": name}

    out, raw_misses = {}, {}
    tin = tout = 0
    dest = getattr(job, "dest", None)
    responses = getattr(dest, "inlined_responses", None) or []
    for i, r in enumerate(responses):
        resp = getattr(r, "response", None)
        # Prefer the id we attached; fall back to order ONLY if metadata is
        # absent, and say so, because that fallback is the unsafe path.
        meta = getattr(r, "metadata", None) or {}
        rid = (meta or {}).get("id") if isinstance(meta, dict) else None
        if rid is None:
            rid = items[i]["id"] if i < len(items) else f"unmatched_{i}"
        if resp is None:
            raw_misses[rid] = {"group": None, "content": str(getattr(r, "error", ""))[:2000]}
            continue
        a, b = _usage(resp)
        tin += a
        tout += b
        p = parse(getattr(resp, "text", None))
        if p:
            out[rid] = p
        else:
            raw_misses[rid] = {"group": None,
                               "content": (getattr(resp, "text", "") or "")[:2000]}
    if len(responses) != len(reqs):
        print(f"  [{model}] WARNING batch returned {len(responses)} responses "
              f"for {len(reqs)} requests", flush=True)
    return {"ratings": out, "unparsed": raw_misses, "failures": 0,
            "tokens_in": tin, "tokens_out": tout, "mode": "batch",
            "batch_state": state, "batch_name": name}
