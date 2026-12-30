"""Phase 26: can a self-hostable generator replace gpt-oss-120b, and how many
GPU-days would Chinchilla-scale generation actually take?

THE PROBLEM THIS SIZES
----------------------
Every synthetic corpus at scale so far came from gpt-oss-120b over OpenRouter.
That is a per-token bill, so "more tokens" and "more languages" both convert
directly into money, and Chinchilla-optimal training for the models in this
programme is far past what has been generated:

    125.6M params x 20 tok/param = 2.5B tokens
    284.8M params x 20 tok/param = 5.7B tokens
    against ~89M synthetic tokens generated for Cirebonese to date

Owned hardware removes the bill and replaces it with a throughput question. This
script answers it by measurement, because the three local anchors on record do
not reconcile with each other:

    RUN2_STATUS   42.7 docs/min at -np 24        -> ~120 tok/s at 168 tok/doc
    phase12       ~12 completion tok/s per stream -> ~96 tok/s at 8 slots
    PLAN2         ~15M raw tokens/day at 8 slots  -> ~174 tok/s

The middle and last disagree by 1.8x at the same slot count, and the first
reports a LOWER rate at three times the concurrency. At least one is measuring
something other than what its units claim. Planning a multi-server, multi-day
campaign on any of them would be building on sand, so this re-measures under one
protocol with the token accounting written down.

WHY THE OLD CARDS MAY BEAT THE DEVELOPMENT BOX
----------------------------------------------
Batched decode is memory-bandwidth-bound, and on that axis the "old" GPUs are
not a downgrade from the RTX 4060 Ti every local figure above was measured on:

    RTX 2080 Ti   352-bit GDDR6  @14 Gbps = 616 GB/s   (2.1x the 4060 Ti)
    GTX 1080 Ti   352-bit GDDR5X @11 Gbps = 484 GB/s   (1.7x the 4060 Ti)
    RTX 4060 Ti   128-bit GDDR6  @18 Gbps = 288 GB/s

So the fleet plan should not assume a penalty for using older silicon. Both cards
also carry 11GB against the 4060 Ti's 16GB, which constrains model size and KV
cache but not decode rate. Measure; do not assume in either direction.

WHAT IT MEASURES, AND WHY THAT AND NOT tok/s
--------------------------------------------
Raw completion tok/s is the wrong figure to plan with. A generator that emits
twice as fast but drifts into Javanese half the time is not twice as productive.
The planning number is USABLE tokens/sec:

    usable_tok_s = completion_tok_s x pass_rate

Pass rate comes from the real G2 filter (`e2_generate.generate_one` -> GlotLID
check plus s_lexicon threshold), not a proxy, so the number is directly
comparable to what the existing corpora were built under:

    gpt-oss-120b   balinese 99.4%   cirebonese 92.4%     (phase12)
    SEA-LION E2B   balinese 96.0%   cirebonese 73.0%     (ralph e2_*_more1)

THE MODEL-CHOICE HYPOTHESIS THIS IS BUILT TO TEST
--------------------------------------------------
The local generator used so far, aisingapore/Gemma-SEA-LION-v4.5-E2B-IT, lists
its languages as en, zh, vi, id, th, fil, ta, ms, my -- no jv, no su. Cirebonese
is Javanese-family, its neighbour is Sundanese, and the dominant local failure
mode was exactly drift to Javanese/Indonesian (81/300 lang_mismatch). So a MODEL
WITH BETTER jv/su COVERAGE MAY PASS MORE THAN A SMALLER ONE WITHOUT IT, which
would make it the cheaper choice per usable token despite being larger. That is
a hypothesis, not a finding -- Balinese is in none of these language lists yet
passed at 96%, so coverage tags plainly do not explain everything.

CANDIDATE MATRIX (11GB per card is the binding constraint)
-----------------------------------------------------------
Two families, and they are not equally safe to bet on.

  DENSE, KNOWN-GOOD ON TURING -- plain GQA transformers, standard attention:
    Qwen/Qwen3-1.7B                1.7B   fp16 ~3.4GB   KV 28 layers x 8 kv
    Qwen/Qwen3-4B-Instruct-2507    4.0B   fp16 ~8.0GB   KV 36 x 8 x 128 = 144KiB/tok
    Qwen/Qwen3-8B                  8.2B   AWQ  ~5.5GB   needs 4-bit to fit
    aisingapore/Llama-SEA-LION-v3-8B-IT   8.0B  AWQ/Q4  ... jv, su

  HYBRID LINEAR ATTENTION -- Qwen3.5, `full_attention_interval: 4`:
    Qwen/Qwen3.5-2B                ~2.2B  fp16 ~4.4GB
    Qwen/Qwen3.5-4B                ~4.3B  fp16 ~8.5GB

The Qwen3.5 config is the interesting one and the risky one at the same time.
Only 1 layer in 4 keeps a KV cache (4 kv heads x 256 head_dim over 8 of 32
layers = 32KiB/token against the dense 4B's 144KiB/token, a 4.5x saving), which
is exactly what an 11GB card wants. But the other 24 layers carry a RECURRENT
STATE that is per-sequence rather than per-token:

    Qwen3.5-4B   32 value heads x 128 x 128 x fp32 x 24 layers ~ 50 MB / sequence
    Qwen3.5-2B   16 value heads x 128 x 128 x fp32 x 18 layers ~ 18 MB / sequence

At 8.5GB of weights the 4B leaves ~2GB, so ~40 concurrent sequences and no more;
the 2B leaves ~6GB and is comfortable past 200. Concurrency is therefore capped
by a DIFFERENT resource than on the dense models, which is one more reason the
sweep below must not be skipped.

TURING IS THE GATE, AND IT IS CHEAP TO TEST
--------------------------------------------
The 2080 Ti is sm_75. That is above vLLM's 7.0 floor, but three things do not
follow from "supported":

  1. NO bfloat16. Turing has no bf16 path, and every config above declares
     bfloat16. Serve with `--dtype float16` or it will refuse or silently fall
     back. Watch for overflow in a model trained in bf16.
  2. NO FlashAttention. The vLLM FA backend wants sm_80+; Turing falls back to
     xformers/FlashInfer. Expect a real but bounded throughput cost.
  3. THE LINEAR-ATTENTION KERNELS ARE THE OPEN QUESTION. Gated-DeltaNet /
     chunked-scan Triton kernels are typically written for sm_80+. If they do
     not compile on sm_75, the whole Qwen3.5 column is unavailable on this fleet
     regardless of how good the model is, and the dense Qwen3 column is the
     answer. Settle this FIRST with one `vllm serve` on one card -- five
     minutes, and it decides which half of the matrix is even reachable.

FP8 needs sm_89 and is out on both cards. AWQ/GPTQ int4 runs on sm_75 via the
plain kernels, but the Marlin fast path needs sm_80, so do not assume quantised
is faster here -- on a card this bandwidth-rich, fp16 may win whenever it fits.

The 1080 Ti (sm_61) is below the vLLM floor entirely and stays a llama.cpp box.
It also cannot run the Qwen3.5 hybrid at all in practice, so if the fleet
standardises on one model, the dense column is what keeps all the cards usable.

USAGE
-----
Serve the candidate, then point this at it. Any OpenAI-compatible endpoint works,
so the same command benchmarks vLLM and llama.cpp identically:

    # 2080 Ti (sm_75) -- note --dtype float16, which is not optional here
    vllm serve Qwen/Qwen3-4B-Instruct-2507 \\
        --dtype float16 --max-model-len 2048 \\
        --gpu-memory-utilization 0.92 --port 8000

    # 1080 Ti (sm_61) -- below vLLM's floor, so llama.cpp is the only option
    llama-server -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf -np 32 -c 65536 --port 8080

    .venv/bin/python autoresearch/experiments/phase26_generator_bench.py \\
        --base-url http://127.0.0.1:8000/v1 \\
        --model Qwen/Qwen3-4B-Instruct-2507 \\
        --label 2080ti-vllm-fp16-qwen3-4b --lang cirebonese --n 200 \\
        --concurrency 8,16,32,64 --gpus 19

Concurrency is swept because the last sweep of this kind found a real optimum
that was not the largest value tried (np=24 beat np=32, and np=32 introduced a
new repetition failure mode). Assume nothing about the peak; measure it.
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

import e2_generate as e2                       # noqa: E402
from llm_client import get_client              # noqa: E402

RESULTS = ROOT / "autoresearch/experiments/results/phase26_generator_bench.json"

# Chinchilla-optimal token budgets for the model sizes in this programme, used
# to turn a measured rate into a fleet plan.
TARGETS = {
    "125.6M @ 20 tok/param": 2_512_000_000,
    "284.8M @ 20 tok/param": 5_696_000_000,
    "1.0B @ 20 tok/param": 20_000_000_000,
}

# Targets above are TRAINING tokens, counted by the ban/cbn_16k tokenizer the
# models actually train on. The generator is billed in ITS OWN tokens, and the
# two do not agree: for gpt-oss-120b the measured ratio was 0.641 training
# tokens per generated token, so "100M generated" bought 62.6M trained.
#
# THIS CONSTANT IS WRONG FOR EVERY CANDIDATE IN THE MATRIX ABOVE and must be
# re-measured per generator before any multi-day run is committed. Qwen3.5
# carries a 248,320-entry vocabulary against Qwen3's 151,936, so its fertility
# on Balinese/Cirebonese is a different number again -- and a generator that
# emits fewer of its own tokens per unit of training text is cheaper per
# training token even at identical raw tok/s. Measure it with the same
# tokenizer pair, on real output, before trusting any figure printed below.
TRAIN_TOKENS_PER_GEN_TOKEN = 0.641


def run_sweep(client, lang, arm, pool, n, workers, tag):
    """One concurrency level. Returns the measured rates and the failure mix."""
    texts, latents = pool
    idx = random.Random(20260819 + workers).sample(range(len(texts)),
                                                   min(n, len(texts)))
    t0 = time.time()
    recs = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(e2.generate_one, client, lang, arm, tag, i,
                          texts[j], latents[j])
                for i, j in enumerate(idx)]
        for f in cf.as_completed(futs):
            recs.append(f.result())
    wall = time.time() - t0

    errs = [r for r in recs if r.get("error")]
    ok = [r for r in recs if not r.get("error")]
    if not ok:
        return {"workers": workers, "n": len(recs), "errors": len(errs),
                "fatal": "every request failed",
                "first_error": errs[0]["error"][:200] if errs else None}

    comp = sum(r.get("completion_tokens") or 0 for r in ok)
    passed = [r for r in ok if r.get("passed")]
    pass_rate = len(passed) / len(ok)
    comp_tok_s = comp / wall
    reasons = Counter(r.get("lid_reason") for r in ok if not r.get("passed"))

    return {
        "workers": workers,
        "n": len(recs),
        "errors": len(errs),
        "wall_seconds": round(wall, 1),
        "docs_per_min": round(len(ok) / wall * 60, 1),
        "tokens_per_doc": round(comp / len(ok), 1),
        "completion_tok_s": round(comp_tok_s, 1),
        "pass_rate": round(pass_rate, 4),
        # the planning number: tokens that survive the filter, per second
        "usable_tok_s": round(comp_tok_s * pass_rate, 1),
        "fail_reasons": dict(reasons.most_common()),
    }


def project(usable_tok_s, gpus=1, ratio=TRAIN_TOKENS_PER_GEN_TOKEN):
    """Measured rate -> wall-clock days per target, for a fleet of `gpus` cards.

    Two conversions happen here and both matter. usable_tok_s is GENERATOR
    tokens that survive the G2 filter; the targets are TRAINING tokens; `ratio`
    bridges them and is a per-generator measurement, not a constant (see the
    note on TRAIN_TOKENS_PER_GEN_TOKEN). Fleet scaling is taken as linear
    because the workload is embarrassingly parallel -- independent prompts, no
    cross-card communication -- which holds only if each card runs its own
    server against a shared work queue rather than one tensor-parallel job.
    """
    out = {}
    gen_per_day = usable_tok_s * 86400
    train_per_day = gen_per_day * ratio
    for name, target in TARGETS.items():
        out[name] = {
            "train_tokens_per_gpu_day": int(train_per_day),
            "gpu_days_for_target": round(target / train_per_day, 1) if train_per_day else None,
            "fleet_days_for_target": (round(target / (train_per_day * gpus), 2)
                                      if train_per_day and gpus else None),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True,
                    help="OpenAI-compatible endpoint, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="model id the server answers to")
    ap.add_argument("--label", required=True,
                    help="how this row is identified, e.g. 2080ti-vllm-awq-8b")
    ap.add_argument("--lang", default="cirebonese",
                    choices=["balinese", "cirebonese"],
                    help="cirebonese is the harder case and the one that "
                         "discriminates between generators")
    ap.add_argument("--arm", default="A", choices=["A", "B"])
    ap.add_argument("--n", type=int, default=200,
                    help="requests per concurrency level")
    ap.add_argument("--concurrency", default="8,16,32,64")
    ap.add_argument("--pool-suffix", default="_filtered",
                    help="exemplar pool: _filtered or _full")
    ap.add_argument("--gpus", type=int, default=1,
                    help="cards of this type in the fleet; scales the "
                         "projection linearly (19 available, 28 best case)")
    args = ap.parse_args()

    # e2 reads these as module constants at import time, so patch them directly
    # rather than setting env vars that have already been consumed.
    e2._ARM_A_POOL_SUFFIX = args.pool_suffix
    os.environ["E2_ARM_A_POOL_SUFFIX"] = args.pool_suffix
    e2.LOCAL_MODEL = args.model

    pool = e2.load_pool(args.lang, args.arm)
    print(f"pool: {len(pool[0]):,} exemplars over "
          f"{len(set(pool[1])):,} latents", flush=True)

    client = get_client(args.base_url)
    levels = [int(x) for x in args.concurrency.split(",")]

    rows = []
    for w in levels:
        print(f"\n--- concurrency {w} ---", flush=True)
        r = run_sweep(client, args.lang, args.arm, pool, args.n, w,
                      f"bench_{args.label}_np{w}")
        rows.append(r)
        if r.get("fatal"):
            print(f"  FATAL: {r['fatal']}  {r.get('first_error')}", flush=True)
            break
        print(f"  {r['docs_per_min']:.1f} docs/min  "
              f"{r['completion_tok_s']:.0f} comp tok/s  "
              f"pass {r['pass_rate']:.1%}  "
              f"-> {r['usable_tok_s']:.0f} USABLE tok/s", flush=True)
        if r["fail_reasons"]:
            print(f"  failures: {r['fail_reasons']}", flush=True)

    good = [r for r in rows if not r.get("fatal")]
    if not good:
        print("\nno usable measurement", flush=True)
        return
    best = max(good, key=lambda r: r["usable_tok_s"])

    print(f"\nBEST for {args.label}: concurrency {best['workers']}, "
          f"{best['usable_tok_s']:.0f} usable tok/s "
          f"({best['pass_rate']:.1%} pass)", flush=True)
    if best["workers"] == levels[-1] and len(good) == len(levels):
        print("  NOTE: the peak is the largest value tried -- extend "
              "--concurrency before trusting it as an optimum", flush=True)

    proj = project(best["usable_tok_s"], gpus=args.gpus)
    per_day = next(iter(proj.values()))["train_tokens_per_gpu_day"]
    print(f"\nFLEET PLAN ({args.gpus} card(s), "
          f"{per_day:,} training tok/GPU-day at ratio "
          f"{TRAIN_TOKENS_PER_GEN_TOKEN})", flush=True)
    for name, p in proj.items():
        print(f"  {name:24s} {p['gpu_days_for_target']:>8} GPU-days"
              f"  ->  {p['fleet_days_for_target']:>7} days on {args.gpus}",
              flush=True)

    # THE BOTTLENECK MOVES. At fleet rates the exemplar pool is exhausted long
    # before the GPUs are. Printing the reuse factor here is the cheapest way to
    # keep that visible: past a handful of reuses per exemplar the marginal
    # document is a near-duplicate, and Chinchilla arithmetic on token COUNT
    # stops describing what the model actually receives.
    n_ex = len(pool[0])
    tok_doc = best.get("tokens_per_doc") or 0
    if n_ex and tok_doc:
        for name, target in TARGETS.items():
            docs = target / TRAIN_TOKENS_PER_GEN_TOKEN / tok_doc
            reuse = docs / n_ex
            flag = "  <-- near-duplicate risk" if reuse > 5 else ""
            print(f"  {name:24s} needs {docs/1e6:8.1f}M docs from "
                  f"{n_ex:,} exemplars = {reuse:6.1f}x reuse{flag}", flush=True)

    rec = {"label": args.label, "model": args.model, "base_url": args.base_url,
           "lang": args.lang, "arm": args.arm, "pool_suffix": args.pool_suffix,
           "measured": datetime.now(timezone.utc).isoformat(),
           "sweep": rows, "best": best, "projection": proj}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    all_rows = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"runs": []}
    all_rows["runs"] = [r for r in all_rows.get("runs", [])
                        if r.get("label") != args.label] + [rec]
    RESULTS.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False))
    print(f"\nwrote {RESULTS}", flush=True)

    ref = [r for r in all_rows["runs"] if r["lang"] == args.lang]
    if len(ref) > 1:
        print(f"\nAll measured configurations on {args.lang}:", flush=True)
        print(f"  {'label':28s} {'usable tok/s':>12s} {'pass':>7s}", flush=True)
        for r in sorted(ref, key=lambda x: -x["best"]["usable_tok_s"]):
            print(f"  {r['label']:28s} {r['best']['usable_tok_s']:12,.0f} "
                  f"{r['best']['pass_rate']:6.1%}", flush=True)


if __name__ == "__main__":
    main()
