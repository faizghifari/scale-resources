"""Build an out-of-distribution evaluation for Cirebonese.

NusaX has no `cbn`, and a Hub search finds no public Cirebonese benchmark at all,
so there is no external held-out set to buy. This builds one from what exists,
using the same decontamination approach that produced `ban_nusax_ood_clean`:
keep only documents with ZERO 10-gram overlap against the training corpus.

Candidate pools and why the obvious one fails:

    cbn_expanded_v4_val    76.02% of 10-grams already in train -> 46 clean docs
    cbn_valid_hq_1000      69.20% of 10-grams already in train -> 629 clean docs

The standard val split is unusable: 353 of its 399 documents touch training text.
`cbn_valid_hq_1000` is a separate pool (653 tok/doc against train's 282, so a
different source mix) and its clean remainder is large enough to score on.

CAVEAT, carried into every result that uses this set: documents are selected ON
DISSIMILARITY to training, so the set is biased toward atypical Cirebonese. Use
it for RANKING checkpoints, not for absolute perplexity comparable across
corpora -- the identical caveat recorded for `ban_nusax_ood_clean`.
"""
import json
import re
from pathlib import Path

from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer

ROOT = Path("/home/haznitrama/scale-resources")
TRAIN = ROOT / "dataset/cpt/cbn_expanded_v4_train"
POOLS = [
    ROOT / "dataset/cpt/cbn_valid_hq_1000",
    ROOT / "dataset/cpt/cbn_expanded_v4_val",
]
OUT = ROOT / "dataset/eval/cbn_ood_clean"
RESULTS = ROOT / "autoresearch/experiments/results/phase20_cbn_eval.json"
TOKENIZER = str(ROOT / "models/tokenizers_v6/cbn_only_16k")
N = 10

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def grams(text, n=N):
    """Hashed n-grams. Hashes not tuples: the Balinese index at tuple width was
    several GB, as int64 hashes it is ~100MB."""
    w = WORD.findall(text.lower())
    return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}


def main():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)

    train_texts = load_from_disk(str(TRAIN))["text"]
    index = set()
    for t in train_texts:
        index |= grams(t)
    print(f"train: {len(train_texts):,} docs, {len(index):,} distinct {N}-grams", flush=True)

    kept, prov, stats = [], [], {}
    for pool in POOLS:
        texts = load_from_disk(str(pool))["text"]
        clean, dirty_ngrams, total_ngrams = [], 0, 0
        for t in texts:
            if not isinstance(t, str) or not t.strip():
                continue
            g = grams(t)
            if not g:
                continue
            total_ngrams += len(g)
            hit = len(g & index)
            dirty_ngrams += hit
            if hit == 0:
                clean.append(t)
        stats[pool.name] = {
            "docs": len(texts),
            "clean_docs": len(clean),
            "ngram_overlap_rate": round(dirty_ngrams / max(1, total_ngrams), 4),
        }
        print(f"{pool.name}: {len(clean):,}/{len(texts):,} clean "
              f"({stats[pool.name]['ngram_overlap_rate']:.2%} of {N}-grams in train)",
              flush=True)
        kept.extend(clean)
        prov.extend([pool.name] * len(clean))

    # Deduplicate across pools -- the two pools may share documents.
    seen, texts, sources = set(), [], []
    for t, p in zip(kept, prov):
        k = t.strip()
        if k in seen:
            continue
        seen.add(k)
        texts.append(t)
        sources.append(p)

    ntok = 0
    for i in range(0, len(texts), 1000):
        ntok += sum(len(x) for x in
                    tok(texts[i:i + 1000], add_special_tokens=False)["input_ids"])

    ds = Dataset.from_dict({"text": texts, "source": sources})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(OUT))

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps({
        "exp": "phase20_build_cbn_eval",
        "out": str(OUT),
        "docs": len(texts),
        "tokens_cbn_only_16k": ntok,
        "tokens_per_doc": round(ntok / max(1, len(texts)), 1),
        "train_source": str(TRAIN),
        "pools": stats,
        "method": f"zero {N}-gram overlap against training corpus, deduplicated",
        "caveats": [
            "NusaX has no cbn and no public Cirebonese benchmark exists, so this is "
            "built from held-out pools rather than bought externally",
            "Documents are selected ON DISSIMILARITY to training -> biased toward "
            "atypical Cirebonese. Use for RANKING checkpoints, not for absolute "
            "perplexity comparable across corpora",
            "cbn_expanded_v4_val is 76.02% contaminated and contributes only 46 docs; "
            "the standard val split alone would have been unusable",
        ],
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nwrote {OUT}", flush=True)
    print(f"  {len(texts):,} docs, {ntok:,} tokens ({ntok/max(1,len(texts)):.0f}/doc)",
          flush=True)
    print(f"  for scale: Balinese NusaX test eval is 400 docs / 12,609 tokens",
          flush=True)


if __name__ == "__main__":
    main()
