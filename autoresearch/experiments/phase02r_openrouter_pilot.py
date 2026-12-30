"""Phase 02r: sub-dollar pilot of the hosted gpt-oss-120b generation path.

PURPOSE
-------
De-risk the full Arm A/B run (~$26) by answering three questions for a few cents:

  Q1 PLUMBING   Does the hosted path work end-to-end -- provider pinning, clean
                OpenAI-schema request, reasoning split out of `content`, the
                existing LID + S_lexicon filters applied unchanged?
  Q2 SIGNAL     Does gap-latent-guided exemplar selection (Arm A) actually shift
                gap-latent coverage relative to random Indonesian exemplars
                (Arm B)? This is the whole premise of Arm A. If the two arms are
                indistinguishable at N=150, spending $26 to scale it up buys a
                null result at 200x the price.
  Q3 PROVIDER   Does fp4 vs bf16 change output quality? The user restricted
                routing to coreweave/fp4 and deepinfra/bf16. Those differ by more
                than a factor of 4 in weight precision, so before pinning one for
                a long run it is worth measuring whether it matters.

DESIGN
------
Main comparison runs on ONE provider (coreweave/fp4) so quantization is held
fixed while arm varies. The provider check then re-runs a SHARED set of Arm A
exemplars on both providers, so provider varies while arm and exemplar are held
fixed. Neither question contaminates the other.

Generation reuses e2_generate.build_system / build_user / seed_for verbatim --
same prompts, same seeds, same filters as every prior arm -- so pilot numbers are
comparable to the existing local-generator runs rather than a fresh baseline.

SCORING
-------
Beyond the existing LID + S_lexicon pass filter, each doc is scored by
fullscale_verifier.gap_coverage, which reconstructs the pipeline the Arm A pool
was actually built from (LaBSE -> corpus-centroid debias -> sae_state_full.pt ->
151-latent gap set). See that module for why none of the pre-existing scorers
match. Coverage is compared against its own chance level: TopK=32 of 6144 latents
fire per text, so 151*32/6144 = 0.79 gap latents fire by construction for a text
with no relationship to the gap set at all.

COST
----
~360 calls, ~400 prompt / ~310 completion tokens each. At coreweave/fp4 rates
($0.03/M prompt, $0.17/M completion) that is roughly $0.02-0.03. Actual spend is
summed from OpenRouter's per-call `usage.cost` and reported, not estimated.

Usage:
  set -a && . ./.env && set +a
  .venv/bin/python autoresearch/experiments/phase02r_openrouter_pilot.py
"""
import concurrent.futures as cf
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR
from e2_generate import build_system, build_user, seed_for, S_LEXICON_PASS_THRESHOLD, MIN_CHARS
from lexicon_utils import lexicon_hints, s_lexicon_score
from lid_utils import check_text
import llm_client
from llm_client import chat

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase02r_openrouter_pilot.json"
OUT_JSONL = CACHE_DIR / "phase02r_pilot_docs.jsonl"

MODEL = "openai/gpt-oss-120b"
BASE_URL = "https://openrouter.ai/api/v1"
PRIMARY_PROVIDER = "coreweave/fp4"
SECOND_PROVIDER = "deepinfra/bf16"

LANG = "balinese"
LANG_CODE = "ban"
# Smoke-tested cost is ~$0.00004/call, so N is set by statistical power, not by
# budget. The pilot's whole job is to decide a $26 spend on the strength of the
# Arm A vs Arm B coverage difference; at n=150/arm that comparison has only ~0.65
# power for the effect size the controls suggest, which risks a false null. n=400
# takes it to ~0.95 and still costs about four cents.
N_PER_ARM = 400
N_PROVIDER_CHECK = 40
MAX_WORKERS = 8
SEED = 42
TAG = "orpilot"


def load_arm_exemplars(n, seed=SEED):
    """Arm A: gap-latent exemplars. Arm B: random Indonesian chunks (same source
    the pool was mined from), matching e2_generate.load_pool's arm-B behaviour."""
    rng = random.Random(seed)
    pool = json.loads((CACHE_DIR / f"gap_exemplar_pool_{LANG_CODE}_filtered.json").read_text())
    a_idx = rng.sample(range(len(pool)), n)
    arm_a = [(pool[i]["text"], int(pool[i]["latent"])) for i in a_idx]

    chunks = json.loads((CACHE_DIR / "chunks_neighbor_ind.json").read_text())
    b_idx = rng.sample(range(len(chunks)), n)
    arm_b = [(chunks[i], None) for i in b_idx]
    return arm_a, arm_b


def generate_one(client, arm, i, exemplar_text, latent, tag):
    hints = lexicon_hints(exemplar_text, LANG, max_hints=10)
    system = build_system(LANG)
    user = build_user(LANG, exemplar_text, hints)
    seed = seed_for(LANG, arm, tag, i)
    t0 = time.time()
    try:
        out = chat(client, system, user, seed=seed, model=MODEL)
    except Exception as e:
        return {"i": i, "arm": arm, "error": f"{type(e).__name__}: {str(e)[:300]}",
                "latent": latent}
    text = out["content"]
    ok_len = len(text) >= MIN_CHARS
    lid_ok, lid_reason, lid_label, lid_prob = check_text(text, LANG) if ok_len else (False, "too_short", None, 0.0)
    slex = s_lexicon_score(text, LANG) if ok_len else 0.0
    return {
        "i": i, "arm": arm, "latent": latent, "tag": tag,
        "exemplar": exemplar_text[:300], "text": text,
        "finish_reason": out["finish_reason"],
        "provider": out["provider"], "cost": out["cost"],
        "prompt_tokens": out["usage"].get("prompt_tokens"),
        "completion_tokens": out["usage"].get("completion_tokens"),
        "reasoning_tokens": out["reasoning_tokens"],
        "lid_ok": lid_ok, "lid_reason": lid_reason, "lid_label": lid_label,
        "s_lexicon": slex,
        "passed": bool(lid_ok and slex >= S_LEXICON_PASS_THRESHOLD),
        "seconds": round(time.time() - t0, 2),
    }


def run_batch(client, items, arm, tag):
    results = [None] * len(items)
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(generate_one, client, arm, i, items[i][0], items[i][1], tag): i
                for i in range(len(items))}
        done = 0
        for fut in cf.as_completed(futs):
            results[futs[fut]] = fut.result()
            done += 1
            if done % 25 == 0:
                print(f"    {done}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)
    return results


def summarise(rows):
    valid = [r for r in rows if r and "error" not in r]
    errs = [r for r in rows if r and "error" in r]
    n = len(valid)
    if not n:
        return {"n": 0, "n_errors": len(errs),
                "error_sample": [e["error"] for e in errs[:3]]}
    n_pass = sum(1 for r in valid if r["passed"])
    reasons = {}
    for r in valid:
        if not r["lid_ok"]:
            reasons[r["lid_reason"]] = reasons.get(r["lid_reason"], 0) + 1
    return {
        "n": n, "n_errors": len(errs),
        "error_sample": [e["error"] for e in errs[:3]],
        "n_pass": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / n, 1),
        "lid_pass_rate_pct": round(100.0 * sum(1 for r in valid if r["lid_ok"]) / n, 1),
        "s_lexicon_mean": round(float(np.mean([r["s_lexicon"] for r in valid])), 4),
        "fail_reason_counts": reasons,
        "mean_chars": int(np.mean([len(r["text"]) for r in valid])),
        "mean_completion_tokens": round(float(np.mean([r["completion_tokens"] or 0 for r in valid])), 1),
        "mean_reasoning_tokens": round(float(np.mean([r["reasoning_tokens"] or 0 for r in valid])), 1),
        "providers": {p: sum(1 for r in valid if r["provider"] == p)
                      for p in sorted({r["provider"] for r in valid if r["provider"]})},
        "cost_usd": round(sum(r["cost"] or 0 for r in valid), 6),
    }


def compare_coverage(counts_a, counts_b, n_boot=20000, seed=SEED):
    """Is Arm A's gap coverage actually higher than Arm B's, or is the gap noise?

    Mann-Whitney rather than a t-test: per-doc counts are small non-negative
    integers with a floor at zero, nothing like normal. The bootstrap CI is on
    the difference of means, which is the quantity that would actually scale up.
    """
    from scipy.stats import mannwhitneyu
    a = np.asarray(counts_a, float)
    b = np.asarray(counts_b, float)
    u, p = mannwhitneyu(a, b, alternative="greater")
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = (rng.choice(a, a.size, replace=True).mean()
                    - rng.choice(b, b.size, replace=True).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) or 1e-9
    return {
        "mean_A": round(float(a.mean()), 4), "mean_B": round(float(b.mean()), 4),
        "diff": round(float(a.mean() - b.mean()), 4),
        "boot95_ci": [round(float(lo), 4), round(float(hi), 4)],
        "mannwhitney_u": float(u), "p_one_sided_A_gt_B": float(p),
        "cohens_d": round(float((a.mean() - b.mean()) / pooled), 4),
        "significant_at_0.05": bool(p < 0.05),
    }


def score_gap_coverage(rows, label):
    """Gap coverage of the PASSING docs -- filtered docs are not what would be
    trained on, so scoring them would flatter whichever arm produces more junk."""
    from fullscale_verifier import gap_coverage
    texts = [r["text"] for r in rows if r and "error" not in r and r["passed"]]
    if len(texts) < 5:
        return {"n_scored": len(texts), "note": "too few passing docs to score"}
    cov = gap_coverage(texts, basis_kind="ban", lang_code=LANG_CODE, device="cpu")
    counts = cov.pop("per_text_count")
    cov["median_fired"] = float(np.median(counts))
    cov["p90_fired"] = float(np.percentile(counts, 90))
    cov["lift_over_chance"] = round(cov["mean_fired"] / cov["chance_mean"], 3)
    print(f"    [{label}] mean_fired={cov['mean_fired']:.2f} of {cov['n_gap_latents']} "
          f"(chance {cov['chance_mean']:.2f}, lift {cov['lift_over_chance']}x) "
          f"zero={cov['frac_zero']:.1%}", flush=True)
    return cov, counts


def hit_own_latent(rows):
    """Arm A only: does a doc generated from latent L's exemplar actually fire L?
    This is the tightest possible test of the guidance mechanism -- it asks about
    the specific latent that was targeted, not aggregate coverage."""
    from fullscale_verifier import activations
    rs = [r for r in rows if r and "error" not in r and r["passed"] and r["latent"] is not None]
    if len(rs) < 5:
        return {"n_scored": len(rs), "note": "too few"}
    acts = activations([r["text"] for r in rs], "ban", device="cpu")
    hits = [bool(acts[j, rs[j]["latent"]] > 0) for j in range(len(rs))]
    return {
        "n_scored": len(rs),
        "own_latent_hit_rate": round(float(np.mean(hits)), 4),
        "chance": round(32 / 6144, 5),
        "lift_over_chance": round(float(np.mean(hits)) / (32 / 6144), 1),
    }


def main():
    t0 = time.time()
    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY not set -- run: set -a && . ./.env && set +a")

    # route the shared client config at OpenRouter, pinned to one provider
    llm_client.LOCAL_BASE_URL = BASE_URL
    llm_client.LOCAL_API_KEY = os.environ["OPENROUTER_API_KEY"]
    llm_client.HOSTED_PROVIDERS = [PRIMARY_PROVIDER]
    llm_client.HOSTED_REASONING_EFFORT = "low"
    from openai import OpenAI
    client = OpenAI(base_url=BASE_URL, api_key=os.environ["OPENROUTER_API_KEY"])

    report = {
        "exp": "phase02r_openrouter_pilot",
        "created": datetime.now(timezone.utc).isoformat(),
        "purpose": "sub-dollar de-risking of the ~$26 hosted Arm A/B run",
        "config": {
            "model": MODEL, "base_url": BASE_URL,
            "primary_provider": PRIMARY_PROVIDER, "second_provider": SECOND_PROVIDER,
            "allow_fallbacks": False, "reasoning_effort": "low",
            "lang": LANG, "n_per_arm": N_PER_ARM,
            "n_provider_check": N_PROVIDER_CHECK,
            "sampling": "temperature=1.0 top_p=0.95 max_tokens=1400",
            "arm_a_pool": f"gap_exemplar_pool_{LANG_CODE}_filtered.json",
            "arm_b_pool": "chunks_neighbor_ind.json (random Indonesian)",
            "verifier": "LaBSE -> corpus-centroid debias -> sae_state_full.pt -> 151 gap latents",
        },
    }

    arm_a, arm_b = load_arm_exemplars(N_PER_ARM)
    print(f"=== Arm A (gap-guided), n={len(arm_a)}, provider={PRIMARY_PROVIDER} ===", flush=True)
    rows_a = run_batch(client, arm_a, "A", TAG)
    print(f"=== Arm B (random exemplar), n={len(arm_b)}, provider={PRIMARY_PROVIDER} ===", flush=True)
    rows_b = run_batch(client, arm_b, "B", TAG)

    report["arm_A"] = summarise(rows_a)
    report["arm_B"] = summarise(rows_b)
    print(json.dumps({"arm_A": report["arm_A"], "arm_B": report["arm_B"]}, indent=2), flush=True)

    # Q3: same exemplars, both providers, arm held fixed
    print(f"=== provider check: {N_PROVIDER_CHECK} shared Arm A exemplars on both ===", flush=True)
    shared = arm_a[:N_PROVIDER_CHECK]
    llm_client.HOSTED_PROVIDERS = [SECOND_PROVIDER]
    rows_second = run_batch(client, shared, "A", TAG + "_p2")
    llm_client.HOSTED_PROVIDERS = [PRIMARY_PROVIDER]
    report["provider_check"] = {
        "note": ("same exemplars and same arm on both providers, so any difference is "
                 "the provider/quantization, not the data"),
        PRIMARY_PROVIDER: summarise(rows_a[:N_PROVIDER_CHECK]),
        SECOND_PROVIDER: summarise(rows_second),
    }

    print("=== scoring gap coverage (CPU; GPU is held by the mixing curve) ===", flush=True)
    cov_a, counts_a = score_gap_coverage(rows_a, "arm_A")
    cov_b, counts_b = score_gap_coverage(rows_b, "arm_B")
    report["gap_coverage"] = {"arm_A": cov_a, "arm_B": cov_b}
    if len(counts_a) >= 20 and len(counts_b) >= 20:
        report["gap_coverage"]["A_vs_B"] = compare_coverage(counts_a, counts_b)
        print("    A vs B:", json.dumps(report["gap_coverage"]["A_vs_B"]), flush=True)
    report["arm_A_own_latent"] = hit_own_latent(rows_a)
    print("    own-latent:", json.dumps(report["arm_A_own_latent"]), flush=True)

    all_rows = [r for r in (rows_a + rows_b + rows_second) if r]
    total_cost = sum(r.get("cost") or 0 for r in all_rows)
    report["spend"] = {
        "total_calls": len(all_rows),
        "total_cost_usd": round(total_cost, 6),
        "cost_per_call_usd": round(total_cost / max(1, len(all_rows)), 8),
        "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in all_rows),
        "completion_tokens": sum(r.get("completion_tokens") or 0 for r in all_rows),
        "reasoning_tokens": sum(r.get("reasoning_tokens") or 0 for r in all_rows),
    }
    report["elapsed_s"] = round(time.time() - t0, 1)

    with open(OUT_JSONL, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSPEND: ${total_cost:.4f} over {len(all_rows)} calls", flush=True)
    print(f"wrote {RESULTS}", flush=True)
    print("PHASE02R COMPLETE", flush=True)


if __name__ == "__main__":
    main()
