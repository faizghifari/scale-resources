"""Phase 12: scale Arm A and Arm B from ~1.9M tokens to a usable budget.

WHY THIS IS NEEDED
------------------
Every mixture result in the programme uses Arm C, because Arm C is the only arm
that exists at scale: 937M tokens against 1.9M each for A and B. So "synthetic
data helps out of distribution" currently means "Arm C helps", and the arms have
never been compared as complements to real data at a budget where the comparison
could matter.

The distributional evidence says that gap is worth closing, and says it in the
direction that contradicts the received view of the arms (armA_b_distribution_gap):

    corpus     AUC vs real   diversity   centroid dist
    real_ban          --        0.8523        0.000
    armB          0.8148        0.8490        0.082
    armA          0.8498        0.8276        0.137
    armC          0.9999        0.5382        0.332

Arm A is 54% MORE diverse than Arm C and 2.4x closer to real Balinese. Arm A's
"low quality" verdict came from downstream perplexity measured in-distribution --
the metric phase10 discredited. Prior work on data mixing (SampleMix, arXiv
2510.01631) weights diversity over quality roughly 80/20 and recommends mixing
multiple generators, so "lower judged quality, still useful" is the expected
result rather than a long shot.

WHAT MAKES THIS TRACTABLE
-------------------------
Worker count, not document length. e2_generate defaults to MAX_WORKERS=8; the
generation itself runs at roughly 12 completion tokens/sec per stream, so
throughput scales with concurrency.

An earlier version of this file lengthened the documents instead, on the theory
that ~71-token outputs made scaling impossible. That was wrong on three measured
counts -- see build_system_long's docstring. Documents stay short, the arms stay
strictly comparable to the existing 1.9M corpora, and the existing filter applies
unchanged.

The pool matters more than the prompt: e2.load_pool defaults to a 661-exemplar
LABELLING subset. This file forces E2_ARM_A_POOL_SUFFIX=_filtered, giving 625,432
exemplars over 131 latents, so a 10M-token run uses each exemplar at most once.

COST, at OpenRouter pricing pulled 2026-08-18 for openai/gpt-oss-120b
($0.03/M prompt, $0.17/M completion):

    30M tokens/arm, both arms   ~$17
    100M tokens/arm, both arms  ~$50

Batch mode would be ~50% cheaper but runs to 24h latency, which consumes the
whole window; this is a deliberate deviation from batch-first for a deadline.

SAFETY
------
--probe runs a small sample, measures real throughput and cost per token, and
extrapolates. Run it before committing to a budget; every estimate above is
arithmetic, not measurement.

--max-spend is a hard stop checked against the cost OpenRouter reports per call,
not against an estimate. The run also appends to its output file and skips
already-generated indices, so an interruption costs nothing but time.

Writes: exp/cache/gen_scaled_<lang>_<arm>.jsonl   (append-only, resumable)
        experiments/results/phase12_scale_arms.json
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import concurrent.futures as cf

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

from common import CACHE_DIR  # noqa: E402
import e2_generate as e2  # noqa: E402
import llm_client  # noqa: E402
from llm_client import get_client, chat  # noqa: E402
from lexicon_utils import s_lexicon_score, lexicon_hints  # noqa: E402
from lid_utils import check_text  # noqa: E402

RESULTS = ROOT / "autoresearch/experiments/results/phase12_scale_arms.json"

# e2_generate.load_pool reads E2_ARM_A_POOL_SUFFIX and DEFAULTS TO EMPTY, which
# selects gap_exemplar_pool_ban.json -- the 661-exemplar / 77-latent LABELLING
# subset, not the generation pool. The pools actually prepared for scaling are:
#     ""          661 exemplars,  77 latents   (labelling subset -- wrong one)
#     _filtered   625,432,       131 latents   <- quality-filtered, use this
#     _full       798,123,       151 latents   (includes exemplars that failed
#                                               filtering; the 20 extra latents
#                                               are those that lost every
#                                               exemplar to the filter)
# At 625k exemplars, a 10M-token run (~12k requests) uses each at most once, so
# there is no reuse and no diversity loss.
#
# _full is the right choice whenever a run would consume a large fraction of
# _filtered: Cirebonese _filtered is 840,254 exemplars / 167 latents, while
# _full is 1,028,944 / 182. Honour the env var so that is selectable per run.
POOL_SUFFIX = os.environ.get("E2_ARM_A_POOL_SUFFIX", "_filtered")
if POOL_SUFFIX not in ("_filtered", "_full"):
    raise SystemExit(f"E2_ARM_A_POOL_SUFFIX must be _filtered or _full, got {POOL_SUFFIX!r}")
os.environ["E2_ARM_A_POOL_SUFFIX"] = POOL_SUFFIX
# Setting the env var is NOT enough: e2_generate reads it into a module-level
# constant at ITS import time, which already happened above. Patch the constant
# directly, and assert the pool actually loaded is the big one.
e2._ARM_A_POOL_SUFFIX = POOL_SUFFIX

MODEL = "openai/gpt-oss-120b"
PROVIDERS = ["coreweave/fp4", "deepinfra/bf16"]   # per project constraint
# Fixed so a resumed run maps request index -> exemplar identically. Changing
# this invalidates resume against an existing JSONL.
POOL_PERM_SEED = 12345
BASE_URL = "https://openrouter.ai/api/v1"
PRICE_PROMPT, PRICE_COMPLETION = 0.03e-6, 0.17e-6  # $/token, for reporting only


def build_system_long(lang):
    """DEPRECATED -- kept only to document why lengthening was abandoned.

    The plan was to request 4-6 paragraphs instead of e2's "SATU paragraf pendek
    (4-8 kalimat)", on the theory that ~71-token documents made scaling
    intractable. Measurement killed that on three counts:

    1. THROUGHPUT. Token throughput is token throughput; document length changes
       the REQUEST COUNT, not tokens/sec. Re-deriving from the probe, short
       documents cost about 19% to per-request overhead, not the ~10x I claimed.
       The real lever is worker count, which e2 leaves at 8.
    2. THE FILTER REJECTS LONG TEXT BY CONSTRUCTION. repeat_ratio is
       1 - type/token ratio, which falls with length by Zipf. At the 0.45
       threshold it rejects 41.7% of REAL Balinese documents of 600-1000 words
       and 66.7% above 1000 -- it would throw away human text.
    3. THE REAL CORPUS IS SHORT. ban_clean_v6 has 30,266 documents under 100
       words and only 71 above 300. Generating long passages produces synthetic
       data unlike the real corpus in length distribution, which is the opposite
       of what a complement should be.

    So generation keeps e2.build_system verbatim, the arms stay comparable to the
    existing 1.9M corpora, and the existing filter applies unchanged.
    """
    raise NotImplementedError("superseded -- see docstring; use e2.build_system")


class Budget:
    """Hard spend stop, driven by the cost OpenRouter reports per call."""

    def __init__(self, cap):
        self.cap, self.spent, self._l = cap, 0.0, threading.Lock()
        self.prompt_tok = self.completion_tok = 0

    def add(self, r):
        with self._l:
            self.spent += float(r.get("cost") or 0.0)
            u = r.get("usage") or {}
            self.prompt_tok += int(u.get("prompt_tokens") or 0)
            self.completion_tok += int(u.get("completion_tokens") or 0)

    def exceeded(self):
        with self._l:
            return self.spent >= self.cap


def tokens_on_disk(path):
    """Completion tokens already generated for this arm, and the rate per doc.

    Sizing must be PER ARM. Arm A averages 210 completion tokens/doc and Arm B
    averages 410 -- their exemplar sources differ in length, so a single shared
    rate under-delivers one arm badly. Reading the arm's own JSONL makes the
    target self-correcting no matter how often the run is resumed.
    """
    tot = n = 0
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                ct = d.get("completion_tokens")
                if ct:
                    tot += int(ct)
                    n += 1
    return tot, (tot / n if n else 0)


def load_done(path):
    """Indices already generated, so an interrupted run resumes for free."""
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["i"])
                except Exception:
                    continue
    return done


def gen_one(client, lang, arm, i, exemplar, latent, budget):
    """Argument orders here mirror e2_generate.generate_one exactly.

    lexicon_hints and s_lexicon_score both take (text, lang) -- text first --
    and check_text returns a 4-tuple (ok, reason, label, prob), not a dict. The
    first version of this file guessed all three and crashed on the first call.
    """
    if budget.exceeded():
        return None
    hints = lexicon_hints(exemplar, lang, max_hints=10)
    try:
        r = chat(client, e2.build_system(lang), e2.build_user(lang, exemplar, hints),
                 seed=e2.seed_for(lang, arm, "scaled", i), model=MODEL,
                 max_tokens=1400, temperature=1.0, top_p=0.95)
    except Exception as e:
        return {"i": i, "error": f"{type(e).__name__}: {e}"}
    budget.add(r)
    text = (r["content"] or "").strip()
    ok_len = len(text) >= e2.MIN_CHARS
    if ok_len:
        lid_ok, lid_reason, lid_label, lid_prob = check_text(text, lang)
        s_lex = s_lexicon_score(text, lang)
    else:
        lid_ok, lid_reason, lid_label, lid_prob, s_lex = False, "too_short", None, 0.0, 0.0
    return {
        "i": i, "arm": arm, "latent": latent, "text": text,
        "n_chars": len(text),
        "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
        "lid_ok": bool(lid_ok), "lid_label": lid_label, "lid_reason": lid_reason,
        "s_lexicon": s_lex,
        "passed": bool(lid_ok and s_lex >= e2.S_LEXICON_PASS_THRESHOLD),
    }


def run(lang, arm, n_requests, workers, budget, out_path):
    # load_pool returns TWO PARALLEL LISTS (texts, latents), not a list of dicts
    texts, latents = e2.load_pool(lang, arm)
    # At ~184-200 tok/doc a 100M-token target needs 500k-545k requests against a
    # 625,432-exemplar pool. run() indexes with i % len(texts), so overshooting
    # wraps around SILENTLY and starts reusing exemplars, which is exactly the
    # diversity loss this pool was chosen to avoid. Warn loudly at 80%, and say
    # what to switch to.
    if n_requests > 0.8 * len(texts):
        print(f"  [{arm}] WARNING: {n_requests:,} requests against a {len(texts):,} "
              f"exemplar pool ({n_requests/len(texts):.0%}). Beyond 100% exemplars "
              f"are REUSED. Switch to E2_ARM_A_POOL_SUFFIX=_full (798,123) if this "
              f"target grows.", flush=True)
    if arm == "A" and len(texts) < 10000:
        raise SystemExit(f"Arm A pool is only {len(texts)} exemplars -- the labelling "
                         f"subset loaded instead of _filtered (625,432). Refusing to "
                         f"generate against a pool that would be reused ~20x.")
    done = load_done(out_path)
    todo = [i for i in range(n_requests) if i not in done]
    print(f"[{arm}] pool {len(texts):,} exemplars; {len(done):,} already done; "
          f"{len(todo):,} to generate at {workers} workers", flush=True)
    if not todo:
        return 0, 0

    client = get_client(BASE_URL)
    llm_client.HOSTED_PROVIDERS = list(PROVIDERS)
    t0, written, kept = time.time(), 0, 0
    with open(out_path, "a", encoding="utf-8") as fh, \
            cf.ThreadPoolExecutor(max_workers=workers) as ex:
        # The exemplar pools are GROUPED BY LATENT -- gap_exemplar_pool_ban_filtered
        # is 131 contiguous blocks, one per latent, largest first. Walking it with
        # a bare `i % len(texts)` therefore consumes whole latents in order, so any
        # run that does not exhaust the pool silently covers only a PREFIX of the
        # latents, biased toward the most populous ones.
        #
        # That is exactly what happened to the 2026-08-19 Arm A corpus: 517,400
        # requests against 625,432 exemplars (83%) drew on only 60 of 131 latents.
        # The remaining 71 contributed nothing.
        #
        # A fixed-seed permutation spreads any prefix evenly across all latents
        # while staying deterministic, so `done` (a set of request indices) still
        # resumes correctly.
        perm = random.Random(POOL_PERM_SEED).sample(range(len(texts)), len(texts))
        futs = {}
        for i in todo:
            j = perm[i % len(texts)]
            futs[ex.submit(gen_one, client, lang, arm, i,
                           texts[j], latents[j], budget)] = i
        for k, fut in enumerate(cf.as_completed(futs), 1):
            rec = fut.result()
            if rec is None:
                continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            kept += bool(rec.get("passed"))
            if k % 500 == 0:
                el = time.time() - t0
                tps = budget.completion_tok / max(el, 1e-9)
                fh.flush()
                print(f"  [{arm}] {k:,}/{len(todo):,}  ${budget.spent:.3f}  "
                      f"{tps:,.0f} completion tok/s  keep {kept/max(written,1):.1%}",
                      flush=True)
            if budget.exceeded():
                print(f"  [{arm}] BUDGET CAP ${budget.cap} reached, stopping", flush=True)
                break
    return written, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="balinese")
    ap.add_argument("--arms", default="A,B")
    ap.add_argument("--probe", type=int, default=0,
                    help="generate this many requests, measure, extrapolate, stop")
    ap.add_argument("--target-tokens", type=float, default=30e6,
                    help="completion tokens wanted PER ARM")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-spend", type=float, default=5.0)
    args = ap.parse_args()

    # llm_client defaults to a local endpoint key; bridge from .env without echoing it
    if not os.environ.get("AUTORESEARCH_LLM_API_KEY", "").startswith("sk-"):
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key and (ROOT / ".env").exists():
            for line in (ROOT / ".env").read_text().splitlines():
                if line.strip().startswith("OPENROUTER_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip("'\"")
                    break
        if not key:
            print("ERROR: no OPENROUTER_API_KEY", flush=True)
            sys.exit(1)
        os.environ["AUTORESEARCH_LLM_API_KEY"] = key
    llm_client.LOCAL_API_KEY = os.environ["AUTORESEARCH_LLM_API_KEY"]
    os.environ.setdefault("AUTORESEARCH_LLM_REASONING", "low")

    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {
        "exp": "phase12_scale_arms",
        "created": datetime.now(timezone.utc).isoformat(),
        "model": MODEL, "providers": PROVIDERS,
        "prompt_change": ("system prompt asks for 4-6 paragraphs instead of one short "
                          "paragraph; this is a deliberate change to the arms, not a "
                          "pure scale-up, and the originals averaged 71 tokens/doc"),
        "runs": {},
    }

    budget = Budget(args.max_spend)
    for arm in args.arms.split(","):
        out = CACHE_DIR / f"gen_scaled_{args.lang}_{arm}.jsonl"
        if args.probe:
            n = args.probe
        else:
            have_tok, per = tokens_on_disk(out)
            per = per or res.get("measured_tokens_per_doc") or 600
            already = len(load_done(out))
            need = max(0, args.target_tokens - have_tok)
            n = already + int(need / per) if need else already
            print(f"[{arm}] sizing: {have_tok/1e6:.2f}M tokens on disk at "
                  f"{per:.0f} tok/doc; need {need/1e6:.2f}M more -> {n:,} total requests",
                  flush=True)
        t0 = time.time()
        # Budget accumulates ACROSS arms, so per-arm stats must be deltas. Dividing
        # the cumulative token count by one arm's document count reported Arm B at
        # 410 tok/doc when it is really 200 -- and briefly looked like a real
        # length difference between the arms.
        tok0, spend0 = budget.completion_tok, budget.spent
        written, kept = run(args.lang, arm, n, args.workers, budget, out)
        el = time.time() - t0
        arm_tok = budget.completion_tok - tok0
        arm_spend = budget.spent - spend0
        per_doc = arm_tok / max(written, 1)
        res["runs"][f"{arm}{'_probe' if args.probe else ''}"] = {
            "requests": written, "passed_filter": kept,
            "keep_rate": round(kept / max(written, 1), 4),
            "completion_tokens": arm_tok,
            "prompt_tokens": budget.prompt_tok,
            "tokens_per_doc": round(per_doc, 1),
            "wall_seconds": round(el, 1),
            "completion_tok_per_s": round(arm_tok / max(el, 1e-9), 1),
            "spend_usd": round(arm_spend, 4),
            "spend_cumulative_usd": round(budget.spent, 4),
            "workers": args.workers,
        }
        # Record this from EVERY run, not just --probe. Sizing the request count
        # from a hardcoded 600 tok/doc default under-delivered Arm A by 3x when
        # the true rate turned out to be 210; a resume then has no way to learn it.
        if written:
            res["measured_tokens_per_doc"] = round(per_doc, 1)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"[{arm}] {written:,} reqs, {kept:,} passed, {per_doc:.0f} tok/doc, "
              f"{arm_tok/1e6:.2f}M tok, {el/60:.1f} min, ${arm_spend:.3f} "
              f"(cumulative ${budget.spent:.3f})", flush=True)

    if args.probe:
        r = next(iter(res["runs"].values()))
        tps = r["completion_tok_per_s"]
        cost_per_m = (budget.spent / max(budget.completion_tok, 1)) * 1e6
        print("\n=== EXTRAPOLATION from measured throughput ===")
        for target in (30e6, 100e6):
            hours = target * 2 / max(tps, 1e-9) / 3600   # both arms
            print(f"  {target/1e6:>5.0f}M tokens/arm, both arms: "
                  f"{hours:>5.1f} h   ${cost_per_m * target * 2 / 1e6:>6.2f}")
        print(f"  (measured {tps:,.0f} completion tok/s at {args.workers} workers, "
              f"${cost_per_m:.3f}/M completion tokens, "
              f"keep rate {r['keep_rate']:.1%})")
    print("PHASE12 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
