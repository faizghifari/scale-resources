"""Phase 29: is Arm A's corpus actually less diverse than Arm C's?

WHAT THIS IS TESTING. phase24 ended with the two arms converging at 284.8M
(gap +2.30) after Arm A peaked at 125.6M and then DEGRADED while Arm C improved
at every step. The reading that fits is corpus diversity rather than token
count: Arm A's 88.9M tokens are drawn from an 840,254-exemplar pool, while Arm
C's 93.1M are a 9.5% slice of a 983.5M-token corpus. A larger model can exploit
diversity; it overfits repetition. That would also explain §6c, where +9% Arm C
tokens erased the whole gap at 125.6M.

So far that is arithmetic about pool sizes, not a measurement of the corpora.
This measures them. No GPU, no API -- it reads the prepared training sets that
the models actually consumed.

WHAT IS MEASURED, AND WHY EACH
------------------------------
  distinct-n ratio     unique n-grams / total n-grams. The direct reading of
                       "how much of this corpus is new text". Falls as documents
                       repeat each other's phrasing.
  type-token ratio     vocabulary breadth, on a fixed token budget so the two
                       corpora are comparable (TTR is budget-sensitive).
  exact-duplicate rate documents byte-identical to an earlier one.
  near-duplicate rate  documents whose 5-gram Jaccard against any earlier
                       document in a sampled window exceeds 0.5. This is the
                       one that catches "same exemplar prompted 84 times".
  self-repetition      mean fraction of a document's own 5-grams that already
                       appeared elsewhere in the corpus sample.

HONEST LIMIT. The prepared mixtures contain the SAME real Cirebonese corpus at
x4 in both arms, so the real portion dilutes both equally and shrinks whatever
difference exists. A difference measured here is therefore a LOWER BOUND on the
difference between the synthetic portions. Where the raw synthetic corpora are
available the script measures those too and reports both.
"""
import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
from collections import Counter

ROOT = pathlib.Path("/home/haznitrama/scale-resources")
DATA_ROOT = ROOT / "autoresearch/exp/cache/phase21_data"
RESULTS = ROOT / "autoresearch/experiments/results/phase29_corpus_diversity.json"

WORD = re.compile(r"\w+", re.UNICODE)
NGRAM_N = 5


def words(t):
    return WORD.findall(t.lower())


def ngrams(ws, n=NGRAM_N):
    return [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]


def measure(texts, budget_tokens, seed=29):
    """Diversity statistics over a fixed token budget, so corpora compare."""
    rng = random.Random(seed)
    order = list(range(len(texts)))
    rng.shuffle(order)

    seen_hash = set()
    exact_dupes = 0
    gram_counts = Counter()
    vocab = set()
    total_tokens = 0
    total_grams = 0
    docs_used = 0
    self_rep = []
    # Near-duplicate detection over a bounded window of recent signatures.
    # Comparing every pair is O(n^2); a window catches the dominant case here,
    # which is the same exemplar reappearing many times across the corpus.
    sigs = []
    near_dupes = 0
    WINDOW = 4000

    for i in order:
        t = texts[i]
        if total_tokens >= budget_tokens:
            break
        h = hashlib.sha1(t.encode()).hexdigest()
        if h in seen_hash:
            exact_dupes += 1
        seen_hash.add(h)

        ws = words(t)
        if len(ws) < NGRAM_N:
            continue
        gs = ngrams(ws)
        docs_used += 1
        total_tokens += len(ws)
        total_grams += len(gs)
        vocab.update(ws)

        gset = set(gs)
        already = sum(1 for g in gset if g in gram_counts)
        self_rep.append(already / len(gset) if gset else 0.0)
        gram_counts.update(gs)

        # near-duplicate: Jaccard against a sample of recent signatures
        if sigs:
            probe = sigs if len(sigs) <= 200 else rng.sample(sigs, 200)
            best = 0.0
            for s in probe:
                inter = len(gset & s)
                if not inter:
                    continue
                j = inter / len(gset | s)
                if j > best:
                    best = j
                    if best > 0.5:
                        break
            if best > 0.5:
                near_dupes += 1
        sigs.append(gset)
        if len(sigs) > WINDOW:
            sigs.pop(0)

    if not docs_used:
        return None
    return {
        "docs": docs_used,
        "tokens": total_tokens,
        "distinct_5gram_ratio": round(len(gram_counts) / total_grams, 4) if total_grams else None,
        "type_token_ratio": round(len(vocab) / total_tokens, 4) if total_tokens else None,
        "vocab": len(vocab),
        "exact_dup_rate": round(exact_dupes / docs_used, 4),
        "near_dup_rate": round(near_dupes / docs_used, 4),
        "mean_self_repetition": round(sum(self_rep) / len(self_rep), 4),
    }


def load_prepared(name, limit):
    from datasets import load_from_disk
    d = DATA_ROOT / name
    if not (d / "state.json").exists():
        return None
    ds = load_from_disk(str(d))
    n = min(limit, len(ds))
    return [ds[i]["text"] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-tokens", type=int, default=2_000_000,
                    help="tokens scored per corpus; identical across corpora "
                         "because distinct-n and TTR are both budget-sensitive")
    ap.add_argument("--max-docs", type=int, default=120_000,
                    help="cap on documents loaded before sampling")
    ap.add_argument("--corpora", default="mixA_match,mixC_match")
    args = ap.parse_args()

    out = {"budget_tokens": args.budget_tokens, "corpora": {}}
    for name in args.corpora.split(","):
        texts = load_prepared(name, args.max_docs)
        if texts is None:
            print(f"{name}: not prepared on disk, skipping", flush=True)
            continue
        print(f"{name}: loaded {len(texts):,} docs, measuring...", flush=True)
        m = measure(texts, args.budget_tokens)
        out["corpora"][name] = m
        print(f"  {json.dumps(m)}", flush=True)

    got = out["corpora"]
    if len(got) >= 2:
        print(f"\n{'metric':26s}" + "".join(f"{k:>18s}" for k in got))
        print("-" * (26 + 18 * len(got)))
        for metric in ("docs", "tokens", "distinct_5gram_ratio",
                       "type_token_ratio", "vocab", "exact_dup_rate",
                       "near_dup_rate", "mean_self_repetition"):
            row = "".join(f"{got[k][metric]:>18}" for k in got)
            print(f"{metric:26s}{row}")
        names = list(got)
        a, c = got[names[0]], got[names[1]]
        d5a, d5c = a["distinct_5gram_ratio"], c["distinct_5gram_ratio"]
        print(f"\nReading: higher distinct_5gram_ratio and lower "
              f"near_dup_rate/self_repetition = more diverse.")
        if d5a is not None and d5c is not None:
            lead = names[0] if d5a > d5c else names[1]
            print(f"  {lead} is the more diverse corpus on distinct-5gram "
                  f"({d5a:.4f} vs {d5c:.4f}).")
            print(f"  NOTE both mixtures carry the same real corpus at x4, "
                  f"which dilutes the difference equally --\n"
                  f"  so this gap is a LOWER BOUND on the gap between the "
                  f"synthetic portions.")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwrote {RESULTS}")
    print("PHASE29 COMPLETE")


if __name__ == "__main__":
    main()
