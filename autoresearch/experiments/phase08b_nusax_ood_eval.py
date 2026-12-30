"""Phase 08b: build an out-of-distribution Balinese eval from NusaX.

WHY NOT LEAVE-ONE-SOURCE-OUT
---------------------------
That was the plan (phase08) and it failed honestly. Recovering per-document
provenance for ban_clean_v6 by matching text back to the raw sources reached
only 63.3% coverage: Wikisource was never persisted as a cleaned dataset, and
some of the pool is NLLB-derived. Building a held-out-source split from 63%
labels would let unlabelled documents from the held-out source stay in training
-- silently defeating the exact thing the eval exists to test. So phase08
refused to emit a split.

An external benchmark is a better answer anyway. A self-made holdout always
shares collection methodology with the training pool; a benchmark built by other
people, for other reasons, does not.

WHY NUSAX
---------
NusaX (Winata et al., ACL 2023, arXiv 2205.15960) is a parallel corpus over
Indonesian and ten local languages including Balinese, CC BY-SA 4.0. It is
expert-generated -- native speakers translated and annotated it -- and its
domain is social-media/review text. Our corpus is Wikisource lontar manuscripts,
BASAbali material and crawl. Different provenance, different register, different
authors, different decade. That is what an OOD eval should look like.

It is also the right shape for the stated objective. NusaX items are short
sentences; ban_clean_v6_val documents are long. The goal is plausible Balinese
"both short and long", and until now nothing has measured the short end.

THE CHECK THAT DECIDES WHETHER THIS IS USABLE
---------------------------------------------
NusaX is only an OOD eval if it is not already in the training data. bali_hq was
assembled from broad Indonesian-NLP sources and could easily have absorbed it.
So this file measures n-gram overlap between NusaX Balinese and
ban_clean_v6_train before doing anything else, and reports contamination rather
than assuming its absence. Reference points for reading the number: held-out
ban_clean_v6_val overlaps train at 0.5536 on 10-grams, because the corpus is
formulaic. A genuinely external source should sit far below that.

Writes: experiments/results/phase08b_nusax_ood.json
        dataset/eval/ban_nusax_ood            (HF dataset, text column)
"""
import csv
import io
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase08b_nusax_ood.json"
OUT_DS = ROOT / "dataset/eval/ban_nusax_ood"

BASE = "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets"
SENTI = [f"{BASE}/sentiment/balinese/{s}.csv" for s in ("train", "valid", "test")]
MT = [f"{BASE}/mt/{s}.csv" for s in ("train", "valid", "test")]

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
MIN_WORDS = 5


def words(t):
    return WORD_RE.findall(t.lower())


def fetch_csv(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return list(csv.DictReader(io.StringIO(r.read().decode("utf-8"))))


def collect():
    texts, provenance = [], {}
    for url in SENTI:
        try:
            rows = fetch_csv(url)
        except Exception as e:
            print(f"  skip {url}: {type(e).__name__}", flush=True)
            continue
        col = next((c for c in ("text", "sentence") if rows and c in rows[0]), None)
        if not col:
            print(f"  {url}: no text column in {list(rows[0].keys())}", flush=True)
            continue
        got = [r[col].strip() for r in rows if r.get(col, "").strip()]
        texts += got
        provenance[url.rsplit("/", 2)[-2] + "/" + url.rsplit("/", 1)[-1]] = len(got)
    for url in MT:
        try:
            rows = fetch_csv(url)
        except Exception as e:
            print(f"  skip {url}: {type(e).__name__}", flush=True)
            continue
        col = next((c for c in rows[0] if "balines" in c.lower()), None) if rows else None
        if not col:
            print(f"  {url}: no balinese column in {list(rows[0].keys())[:8]}", flush=True)
            continue
        got = [r[col].strip() for r in rows if r.get(col, "").strip()]
        texts += got
        provenance["mt/" + url.rsplit("/", 1)[-1]] = len(got)
    # dedupe, keep order
    seen, out = set(), []
    for t in texts:
        k = " ".join(words(t))
        if k and k not in seen and len(words(t)) >= MIN_WORDS:
            seen.add(k)
            out.append(t)
    return out, provenance


def main():
    from datasets import Dataset, load_from_disk

    print("downloading NusaX Balinese...", flush=True)
    texts, prov = collect()
    print(f"  {len(texts):,} unique Balinese items from {len(prov)} files", flush=True)
    if not texts:
        print("ERROR: nothing downloaded", flush=True)
        sys.exit(1)

    print("indexing ban_clean_v6_train n-grams...", flush=True)
    train = load_from_disk(str(ROOT / "dataset/cpt/ban_clean_v6_train"))["text"]
    idx = {n: set() for n in (5, 10)}
    for t in train:
        w = words(t)
        for n in idx:
            for i in range(len(w) - n + 1):
                idx[n].add(hash(tuple(w[i:i + n])))

    def overlap(items):
        out = {}
        for n in (5, 10):
            tot = hit = 0
            for t in items:
                w = words(t)
                for i in range(len(w) - n + 1):
                    tot += 1
                    hit += hash(tuple(w[i:i + n])) in idx[n]
            out[f"{n}gram_overlap"] = round(hit / tot, 4) if tot else None
            out[f"n_{n}grams"] = tot
        return out

    ov = overlap(texts)
    # exact-document contamination: how many NusaX items appear verbatim in train
    train_norm = {" ".join(words(t)) for t in train}
    exact = sum(1 for t in texts if " ".join(words(t)) in train_norm)

    val = load_from_disk(str(ROOT / "dataset/cpt/ban_clean_v6_val"))["text"][:400]
    ov_val = overlap(val)

    lens = [len(words(t)) for t in texts]
    res = {
        "exp": "phase08b_nusax_ood",
        "created": datetime.now(timezone.utc).isoformat(),
        "why": ("leave-one-source-out failed at 63.3% provenance coverage (phase08); "
                "an external benchmark is a stronger OOD test anyway"),
        "source": "NusaX (Winata et al., ACL 2023, arXiv 2205.15960), CC BY-SA 4.0",
        "files": prov,
        "n_items": len(texts),
        "words_per_item": {"mean": round(sum(lens) / len(lens), 1),
                           "min": min(lens), "max": max(lens)},
        "contamination": {
            "nusax_vs_train": ov,
            "reference_v6val_vs_train": ov_val,
            "exact_duplicate_items": exact,
            "reading": ("v6_val is the in-distribution reference: it overlaps train at "
                        f"{ov_val['10gram_overlap']} on 10-grams because the corpus is "
                        "formulaic. NusaX far below that means genuinely out of "
                        "distribution; NusaX near or above it means contaminated and "
                        "unusable as an OOD eval."),
        },
    }
    ratio = (ov["10gram_overlap"] / ov_val["10gram_overlap"]
             if ov_val["10gram_overlap"] else float("nan"))
    res["verdict"] = (
        f"USABLE as OOD eval: 10-gram overlap {ov['10gram_overlap']} is "
        f"{ratio:.2f}x the in-distribution reference, {exact} exact duplicates"
        if ratio < 0.5 and exact < len(texts) * 0.01 else
        f"CONTAMINATED: 10-gram overlap {ov['10gram_overlap']} is {ratio:.2f}x the "
        f"in-distribution reference with {exact} exact duplicates -- do not use")

    # Salvage: keep only items with ZERO 10-gram overlap with training. Those are
    # provably unseen, so they form a small but genuinely held-out set.
    #
    # Read it with the selection bias in mind. Filtering ON dissimilarity to the
    # training corpus selects for atypical text, so this subset is harder than a
    # random sample of Balinese would be, and absolute perplexities on it are not
    # comparable to ban_clean_v6_val. What it CAN do is rank models -- which is
    # the only thing we need it for.
    clean = []
    for t in texts:
        w = words(t)
        gs = [hash(tuple(w[i:i + 10])) for i in range(len(w) - 9)]
        if gs and not any(g in idx[10] for g in gs):
            clean.append(t)
    res["decontaminated_subset"] = {
        "n_items": len(clean),
        "pct_of_nusax": round(100 * len(clean) / len(texts), 1),
        "caveat": ("selected for zero 10-gram overlap with training, so biased "
                   "toward atypical text; use for RANKING models, not for absolute "
                   "perplexity comparable to the in-distribution val set"),
    }
    if clean:
        Dataset.from_dict({"text": clean}).save_to_disk(str(OUT_DS) + "_clean")
        print(f"  decontaminated subset: {len(clean)} items -> {OUT_DS}_clean", flush=True)

    OUT_DS.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict({"text": texts}).save_to_disk(str(OUT_DS))
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("n_items", "words_per_item", "contamination",
                                          "verdict")}, indent=2, ensure_ascii=False)[:1800],
          flush=True)
    print("PHASE08B COMPLETE", flush=True)


if __name__ == "__main__":
    main()
