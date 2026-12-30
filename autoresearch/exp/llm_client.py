"""Shared OpenAI-compatible client config for the locally self-hosted generator.

base_url/model are config values (not hardcoded call sites) so that if llama.cpp
serving has to be abandoned, switching to a user-hosted LM Studio endpoint is a
one-line change here (see DECISIONS D007/D008).
"""
import os
from openai import OpenAI

LOCAL_BASE_URL = os.environ.get("AUTORESEARCH_LLM_BASE_URL", "http://127.0.0.1:8080/v1")
LOCAL_MODEL = os.environ.get("AUTORESEARCH_LLM_MODEL", "gemma-sealion")
LOCAL_API_KEY = os.environ.get("AUTORESEARCH_LLM_API_KEY", "not-needed")

# top_k/min_p/repeat_penalty are llama.cpp extensions. They are NOT part of the
# OpenAI schema, and hosted gateways (OpenRouter and most providers behind it)
# reject unknown body fields with a 400 rather than ignoring them. This is the
# single porting gotcha for moving arms A/B onto a hosted gpt-oss-120b; base_url,
# model and api_key are already env-driven and need no code change.
LLAMACPP_EXTRA_BODY = {"top_k": 64, "min_p": 0.0, "repeat_penalty": 1.0}

GENERATION_SAMPLING = dict(
    temperature=1.0,
    top_p=0.95,
    max_tokens=1400,
    extra_body=dict(LLAMACPP_EXTRA_BODY),
)

# Hosts that accept llama.cpp's extra sampling fields. Anything else (a real
# gateway) gets a clean OpenAI-schema request.
_LOCAL_HOST_HINTS = ("127.0.0.1", "localhost", "0.0.0.0", "::1")
# Self-hosted llama.cpp is not always on loopback. The generation fleet moved to
# the `taco` container on 2026-09-02 (decision D8), and a bare IP would otherwise
# be treated as a HOSTED endpoint -- which strips the llama.cpp sampling fields
# and attaches OpenRouter provider pinning to a server that has never heard of
# OpenRouter. Extend with AUTORESEARCH_LLM_LOCAL_HOSTS=host1,host2.
_LOCAL_HOST_HINTS += tuple(
    h.strip() for h in os.environ.get(
        "AUTORESEARCH_LLM_LOCAL_HOSTS", "taco").split(",")
    if h.strip())

# Disable chain-of-thought on self-hosted reasoning models. Gemma-SEA-LION-v4.5
# is one: left on, it spends the whole token budget on English reasoning and
# returns `content` EMPTY while still billing every token as completion, which
# inverted the phase62 throughput ranking (F26). llama.cpp forwards
# chat_template_kwargs to the chat template; models without a thinking switch
# ignore it.
LOCAL_NO_THINK = os.environ.get("AUTORESEARCH_LLM_NO_THINK", "1") != "0"

# OpenRouter provider pinning. Without this, OpenRouter load-balances across ~20
# endpoints for gpt-oss-120b whose quantizations range fp4..bf16, so successive
# calls in one run would come from different numerical precisions -- an
# uncontrolled variable sitting directly inside the generator. allow_fallbacks is
# forced False so a busy provider yields an error we can see rather than a silent
# swap to an unpinned endpoint.
# Slugs are endpoint tags from /api/v1/models/<model>/endpoints, e.g.
# "coreweave/fp4", "deepinfra/bf16".
HOSTED_PROVIDERS = [p for p in os.environ.get("AUTORESEARCH_LLM_PROVIDERS", "").split(",") if p.strip()]
# gpt-oss is a reasoning model: it emits reasoning tokens that are billed as
# output. They arrive in a separate `reasoning` field, so `content` stays clean,
# but effort still controls cost. Low keeps a short paragraph task cheap.
HOSTED_REASONING_EFFORT = os.environ.get("AUTORESEARCH_LLM_REASONING", "low")


def is_local_endpoint(base_url: str = None) -> bool:
    url = base_url or LOCAL_BASE_URL
    return any(h in url for h in _LOCAL_HOST_HINTS)


def get_client(base_url: str = None) -> OpenAI:
    return OpenAI(base_url=base_url or LOCAL_BASE_URL, api_key=LOCAL_API_KEY)


def chat(client: OpenAI, system: str, user: str, seed: int, model: str = None, **overrides):
    params = dict(GENERATION_SAMPLING)
    params.update(overrides)
    # drop the llama.cpp-only fields when talking to a hosted endpoint, and pin
    # the provider so quantization does not vary call to call
    hosted = not is_local_endpoint(str(getattr(client, "base_url", "") or LOCAL_BASE_URL))
    if hosted:
        eb = dict(params.get("extra_body") or {})
        for k in LLAMACPP_EXTRA_BODY:
            eb.pop(k, None)
        if HOSTED_PROVIDERS:
            eb["provider"] = {"order": list(HOSTED_PROVIDERS), "allow_fallbacks": False}
        if HOSTED_REASONING_EFFORT:
            eb["reasoning"] = {"effort": HOSTED_REASONING_EFFORT}
        if eb:
            params["extra_body"] = eb
        else:
            params.pop("extra_body", None)
    elif LOCAL_NO_THINK:
        eb = dict(params.get("extra_body") or {})
        ctk = dict(eb.get("chat_template_kwargs") or {})
        ctk.setdefault("enable_thinking", False)
        eb["chat_template_kwargs"] = ctk
        params["extra_body"] = eb
    resp = client.chat.completions.create(
        model=model or LOCAL_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        seed=seed,
        **params,
    )
    msg = resp.choices[0].message
    content = (msg.content or "").strip()
    finish_reason = resp.choices[0].finish_reason
    usage = resp.usage.model_dump() if resp.usage else {}
    # Tokens billed as completion that never reached `content` are reasoning
    # waste. Surfacing it per call is what makes F26 impossible to repeat: a
    # throughput number is only meaningful next to the text it produced.
    comp = usage.get("completion_tokens") or 0
    reasoning = (getattr(msg, "reasoning_content", None)
                 or getattr(msg, "reasoning", None) or "")
    return {
        "content": content,
        "content_chars": len(content),
        "chars_per_completion_token": round(len(content) / comp, 3) if comp else None,
        "reasoning_chars": len(reasoning or ""),
        "finish_reason": finish_reason,
        "usage": usage,
        # which endpoint actually served it (OpenRouter echoes this) and what it
        # cost, so a run can be audited after the fact instead of estimated
        "provider": getattr(resp, "provider", None),
        "cost": usage.get("cost"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
    }
