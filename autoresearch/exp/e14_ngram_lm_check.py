"""Phase 2/3 E14, candidate 2 -- n-gram LM perplexity filter (fallback for KenLM).

kenlm's pip package only ships query bindings (Model/LanguageModel), not the lmplz/
build_binary training CLI (needs a separate C++ toolkit build) -- per D026, falling
back to a pure-Python/numpy word-trigram model with stupid backoff, trained on
Balinese HQ text, validated the same way as the discriminator (E14 candidate 1):
does held-out HQ perplexity separate cleanly from Phase-1 synthetic perplexity?

Usage: .venv/bin/python exp/e14_ngram_lm_check.py
Writes: ralph/results/e14_ngram_lm.json
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR, REPO_ROOT

from datasets import load_from_disk

SEED = 42
N_TRAIN_DOCS = 20000
N_HELDOUT_HQ = 150
N_SYNTH = 150
BACKOFF_ALPHA = 0.4

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    return _TOKEN_RE.findall(text.lower())


class TrigramLM:
    def __init__(self):
        self.unigram = Counter()
        self.bigram = Counter()
        self.trigram = Counter()
        self.bigram_ctx = Counter()  # count of (w1,w2) contexts
        self.unigram_ctx = Counter()  # count of (w1) contexts
        self.vocab = set()
        self.total_tokens = 0

    def fit(self, docs):
        for text in docs:
            toks = ["<s>", "<s>"] + tokenize(text) + ["</s>"]
            for t in toks:
                self.unigram[t] += 1
                self.vocab.add(t)
                self.total_tokens += 1
            for i in range(len(toks) - 1):
                self.bigram[(toks[i], toks[i + 1])] += 1
                self.unigram_ctx[toks[i]] += 1
            for i in range(len(toks) - 2):
                self.trigram[(toks[i], toks[i + 1], toks[i + 2])] += 1
                self.bigram_ctx[(toks[i], toks[i + 1])] += 1

    def prob(self, w1, w2, w3):
        ctx3 = (w1, w2)
        if self.bigram_ctx[ctx3] > 0 and self.trigram[(w1, w2, w3)] > 0:
            return self.trigram[(w1, w2, w3)] / self.bigram_ctx[ctx3]
        if self.unigram_ctx[w2] > 0 and self.bigram[(w2, w3)] > 0:
            return BACKOFF_ALPHA * self.bigram[(w2, w3)] / self.unigram_ctx[w2]
        if self.unigram[w3] > 0:
            return BACKOFF_ALPHA * BACKOFF_ALPHA * self.unigram[w3] / self.total_tokens
        return BACKOFF_ALPHA ** 3 / (len(self.vocab) + 1)  # unseen-word floor

    def perplexity(self, text):
        toks = ["<s>", "<s>"] + tokenize(text) + ["</s>"]
        if len(toks) <= 2:
            return None
        logp_sum = 0.0
        n = 0
        for i in range(2, len(toks)):
            p = self.prob(toks[i - 2], toks[i - 1], toks[i])
            logp_sum += math.log(max(p, 1e-12))
            n += 1
        if n == 0:
            return None
        return math.exp(-logp_sum / n)


def load_synthetic_sample(n, seed=SEED):
    texts = []
    for fname in ("gen_ban_A_pilot.jsonl", "gen_ban_B_full.jsonl"):
        path = CACHE_DIR / fname
        if not path.exists():
            continue
        for line in open(path):
            d = json.loads(line)
            if d.get("passed") and d.get("text"):
                texts.append(d["text"])
    rng = random.Random(seed)
    if len(texts) > n:
        texts = rng.sample(texts, n)
    return texts


def main():
    ds = load_from_disk(str(REPO_ROOT / "dataset/bali_hq/all_bali_hq_dedup"))
    n = len(ds)
    rng = random.Random(SEED)
    idx = list(range(n))
    rng.shuffle(idx)
    train_idx = idx[:N_TRAIN_DOCS]
    heldout_idx = idx[N_TRAIN_DOCS : N_TRAIN_DOCS + N_HELDOUT_HQ]

    print(f"training trigram LM on {len(train_idx)} HQ docs...", flush=True)
    lm = TrigramLM()
    train_texts = [ds[i]["text"] for i in train_idx if ds[i]["text"]]
    lm.fit(train_texts)
    print(f"vocab={len(lm.vocab)} total_tokens={lm.total_tokens}", flush=True)

    heldout_texts = [ds[i]["text"] for i in heldout_idx if ds[i]["text"]]
    synth_texts = load_synthetic_sample(N_SYNTH)

    hq_ppl = [p for p in (lm.perplexity(t) for t in heldout_texts) if p is not None]
    synth_ppl = [p for p in (lm.perplexity(t) for t in synth_texts) if p is not None]

    import statistics
    hq_mean, hq_median = statistics.mean(hq_ppl), statistics.median(hq_ppl)
    synth_mean, synth_median = statistics.mean(synth_ppl), statistics.median(synth_ppl)

    # simple separation check: does a threshold at the HQ 90th percentile catch most
    # synthetic docs as "different" (either much higher or much lower ppl)?
    hq_sorted = sorted(hq_ppl)
    p90 = hq_sorted[int(0.9 * len(hq_sorted))]
    p10 = hq_sorted[int(0.1 * len(hq_sorted))]
    synth_outside_hq_range = sum(1 for p in synth_ppl if p > p90 or p < p10)

    out = {
        "exp": "e14_ngram_lm",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "n_train_docs": len(train_texts),
            "n_heldout_hq": len(heldout_texts),
            "n_synthetic": len(synth_texts),
            "synthetic_source": "Phase 1 Arm A (pilot) + Arm B (full) Balinese generations, passed=True only",
            "model": "word-trigram, stupid backoff (alpha=0.4), no smoothing beyond backoff",
        },
        "e14_ngram_lm": {
            "hq_ppl_mean": round(hq_mean, 2),
            "hq_ppl_median": round(hq_median, 2),
            "synth_ppl_mean": round(synth_mean, 2),
            "synth_ppl_median": round(synth_median, 2),
            "hq_ppl_p10": round(p10, 2),
            "hq_ppl_p90": round(p90, 2),
            "pct_synthetic_outside_hq_10_90_range": round(100.0 * synth_outside_hq_range / len(synth_ppl), 1) if synth_ppl else None,
        },
        "notes": (
            f"Word-trigram model (stupid backoff, no lmplz/kenlm-CLI available -- see "
            "D026) trained on {0} Balinese HQ docs. Held-out HQ perplexity: mean={1}, "
            "median={2}. Phase-1-synthetic perplexity: mean={3}, median={4}. "
            "{5}% of synthetic docs fall outside the HQ 10th-90th percentile PPL range "
            "-- {6}."
        ).format(
            len(train_texts), round(hq_mean, 2), round(hq_median, 2),
            round(synth_mean, 2), round(synth_median, 2),
            round(100.0 * synth_outside_hq_range / len(synth_ppl), 1) if synth_ppl else "N/A",
            "meaningful separation, worth including in the gate" if synth_ppl and (synth_outside_hq_range / len(synth_ppl)) > 0.3
            else "weak separation -- this simple trigram proxy is NOT a strong standalone signal, discriminator (candidate 1) is the stronger validated component",
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "e14_ngram_lm.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["e14_ngram_lm"], indent=2))
    print("wrote ralph/results/e14_ngram_lm.json")


if __name__ == "__main__":
    main()
