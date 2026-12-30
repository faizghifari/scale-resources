"""Phase 08 (step 1 of the OOD eval): label every v6 document with its source.

WHY
---
ban_clean_v6_val is a RANDOM sample of the same pooled, deduplicated source set
as ban_clean_v6_train (phase02e_rebuild_clean_corpora.py:186-190). Same sources,
same registers, same genres. So it measures how well a model fits OUR CORPUS,
not whether it has learned Balinese -- and that distinction is load-bearing,
because the programme's headline result is that repeating the corpus improves
that number 10x.

The corpus is also unusually formulaic: held-out human Balinese shares 55.4% of
its 10-grams verbatim with the training split. A model can score well by
learning Wikisource catalogue boilerplate.

The fix is a leave-one-source-out eval: hold out an ENTIRE source, train without
it, and evaluate on it. That is a genuine generalisation test -- different
provenance, different register, no shared boilerplate. But v6 carries only a
`text` column; the provenance was discarded during cleaning. This file recovers
it.

METHOD, AND ITS LIMIT
---------------------
Match v6 documents back to the raw per-source datasets by normalised text.
Cleaning modified some documents (phase02q stripped trilingual boilerplate,
earlier stages stripped wikitext), so exact matching will not recover
everything. Two passes:

  1. exact match on whitespace-normalised text
  2. match on a normalised 200-character prefix, which survives edits confined
     to the tail of a document (the trilingual strip removed trailing blocks)

Documents matched by neither are reported as "unknown" rather than assigned to a
best guess. If coverage is poor the leave-one-source-out design has to be rebuilt
from the raw sources instead of recovered, and this file says so rather than
producing a mislabelled split -- a wrong source label would silently leak the
held-out source back into training, which is exactly the failure this eval
exists to avoid.

Writes: experiments/results/phase08_source_labels.json
        exp/cache/ban_v6_source_labels.json  ({split: [label per doc]})
"""
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase08_source_labels.json"
LABELS = ROOT / "autoresearch/exp/cache/ban_v6_source_labels.json"

WS = re.compile(r"\s+")
PREFIX_CHARS = 200

# label -> list of candidate dataset dirs (first that exists wins)
RAW_SOURCES = {
    "glotcc":     ["dataset/glotcc_ban/v1.0/ban-Latn", "dataset/glotcc_ban/v1.0"],
    "hplt":       ["dataset/hplt_ban/ban_Latn"],
    "bali_hq":    ["dataset/bali_hq/all_bali_hq_dedup", "dataset/bali_hq/all_bali_hq_clean",
                   "dataset/bali_hq/all_bali_hq"],
    "glot500":    ["dataset/bali_hq/bali_glot500"],
    # phase02m extracted Wikisource from banwikisource.xml; if it never persisted
    # a cleaned dataset these documents stay 'unknown' and the verdict says so
    "wikisource": ["dataset/cpt/ban_wikisource_clean", "dataset/wikisource_ban_clean",
                   "dataset/cpt/ban_wikisource", "dataset/wikisource_ban"],
}
V6 = {"train": "dataset/cpt/ban_clean_v6_train", "val": "dataset/cpt/ban_clean_v6_val"}


def norm(t):
    return WS.sub(" ", t).strip().lower()


def load_texts(rel):
    """Read a source directory whether it is a saved HF dataset or raw parquet.

    glotcc_ban and hplt_ban are parquet downloads, not save_to_disk output, so
    the first attempt at this file silently reported them as unreadable and
    dropped coverage to 59%.
    """
    from datasets import load_from_disk, load_dataset
    p = ROOT / rel
    if not p.exists():
        return None
    d = None
    try:
        d = load_from_disk(str(p))
    except Exception:
        files = sorted(str(x) for x in p.rglob("*.parquet"))
        if not files:
            files = sorted(str(x) for x in p.rglob("*.jsonl"))
            if files:
                try:
                    d = load_dataset("json", data_files=files, split="train")
                except Exception:
                    return None
        else:
            try:
                d = load_dataset("parquet", data_files=files, split="train")
            except Exception:
                return None
    if d is None:
        return None
    if hasattr(d, "keys") and not hasattr(d, "column_names"):
        d = d[list(d.keys())[0]]
    cols = d.column_names
    col = next((c for c in ("text", "content", "raw_content", "document") if c in cols),
               cols[0])
    return list(d[col])


def main():
    from datasets import load_from_disk

    exact, prefix = {}, {}
    found = {}
    for label, cands in RAW_SOURCES.items():
        texts = None
        for c in cands:
            texts = load_texts(c)
            if texts:
                found[label] = {"dir": c, "docs": len(texts)}
                break
        if not texts:
            print(f"  [{label}] no readable source dir among {cands}", flush=True)
            continue
        print(f"  [{label}] {found[label]['dir']}  {len(texts):,} docs", flush=True)
        for t in texts:
            n = norm(t)
            if not n:
                continue
            # first writer wins; collisions across sources are counted below
            exact.setdefault(n, label)
            prefix.setdefault(n[:PREFIX_CHARS], label)

    res = {
        "exp": "phase08_source_labels",
        "created": datetime.now(timezone.utc).isoformat(),
        "purpose": ("recover per-document provenance for ban_clean_v6 so a "
                    "leave-one-source-out OOD eval can be built"),
        "raw_sources_found": found,
        "n_exact_keys": len(exact),
        "n_prefix_keys": len(prefix),
        "splits": {},
    }

    out_labels = {}
    for split, rel in V6.items():
        docs = list(load_from_disk(str(ROOT / rel))["text"])
        labels, how = [], Counter()
        for t in docs:
            n = norm(t)
            lab = exact.get(n)
            if lab:
                how["exact"] += 1
            else:
                lab = prefix.get(n[:PREFIX_CHARS])
                how["prefix" if lab else "unknown"] += 1
            labels.append(lab or "unknown")
        out_labels[split] = labels
        c = Counter(labels)
        tot = len(labels)
        res["splits"][split] = {
            "n_docs": tot,
            "match_method": dict(how),
            "coverage": round(1 - c["unknown"] / tot, 4),
            "by_source": {k: {"docs": v, "pct": round(100 * v / tot, 2)}
                          for k, v in c.most_common()},
        }
        print(f"[{split}] {tot:,} docs, coverage {res['splits'][split]['coverage']:.1%}",
              flush=True)
        print(f"   {dict(c.most_common())}", flush=True)

    cov = min(res["splits"][s]["coverage"] for s in res["splits"])
    res["verdict"] = (
        "usable: build leave-one-source-out splits from these labels" if cov >= 0.80 else
        "INSUFFICIENT: coverage below 80%. Do not build the OOD split from these "
        "labels -- an unknown document from the held-out source would leak back into "
        "training and defeat the eval. Rebuild the corpus from raw sources carrying a "
        "provenance column instead.")
    print(f"\nVERDICT: {res['verdict']}", flush=True)

    LABELS.parent.mkdir(parents=True, exist_ok=True)
    LABELS.write_text(json.dumps(out_labels))
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("PHASE08 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
