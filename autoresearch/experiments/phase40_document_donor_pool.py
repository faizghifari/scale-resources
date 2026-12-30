#!/usr/bin/env python
"""Phase 40 (#68 clamp 2): give every gap-latent exemplar its SOURCE DOCUMENT back.

WHAT #68 ESTABLISHED. Arm A's document form has two clamps. Clamp 1 was the prompt
("SATU paragraf pendek (4-8 kalimat)"), and phase 37 showed one added clause moves
the register score 0.219 -> 0.805 while phase 34 showed one swapped clause widens
length CV 0.22 -> 0.91. Clamp 2 was never tested: the donor pool is not made of
documents at all, but of PARAGRAPH chunks -- median 36 words, hard maximum 99 -- so
even an unclamped prompt has no long-form Indonesian to inherit structure from.

WHY THE FIX IS CHEAP. Nothing needs regenerating. The verified pipeline is:

    dataset/id_hq/id_hq_data_dedup_filtered      605,224 Indonesian documents
      -> common.paragraph_chunks(max_chars=1000)   paragraphs, in document order
      -> chunks_neighbor_ind_full.json             2,784,231 chunks, what the SAE saw
      -> gap_exemplar_pool_cbn_full.json           exemplars stored as chunk[:300]
      -> gap_exemplar_pool_cbn_filtered.json       {text, latent, activation}

The pool kept only the truncated chunk text, so the link to the source document was
dropped -- but never lost, because the chunking is deterministic and unshuffled.
Replaying it with provenance reproduces all 2,784,231 chunks positionally (100%) and
joins 100% of the 840,254 exemplars back to their source document.

THREE CLAMPS, NOT TWO. Tracing this turned up one #68 missed. Arm A's ~99-word donor
ceiling is a truncation of a truncation of a split:
    document (median 336 words)
      -> paragraph chunk       (max_chars=1000)
      -> stored exemplar       chunks_neighbor[gidx][:300]   <- priority13b line 180
Even lifting the prompt and using whole paragraphs would leave the 300-char store in
place, so all three have to move together.

THE HEADROOM THIS BUYS (measured, not estimated):
    current donor (stored exemplar)   median  37 words, max      80
    source document                   median 336 words, max 108,554
    Arm C's donor (full ind. doc)     median 366 words, max   3,795
Arm A's donor becomes comparable to Arm C's instead of an order of magnitude shorter
-- 9.08x more words at the median -- which is the asymmetry SS8i measured (donor->output
length correlation: Arm C 0.589, Arm A 0.003). 351,070 distinct source documents sit
behind the 840,254 exemplars.

WHAT THIS SCRIPT DOES AND DOES NOT DO. It only builds and validates the mapping --
no generation, no spend, no GPU. It writes an enriched pool carrying the source
document alongside each exemplar, so a later run can condition on the document while
still being steered by the same gap latent. Whether that actually lifts Arm A is the
NEXT experiment; this one earns the right to run it.

THE JOIN MUST BE VERIFIED, NOT ASSUMED. If the re-derived chunks do not reproduce the
originals exactly, the mapping is silently wrong and every downstream exemplar gets
the wrong document. Coverage is therefore reported, and the script refuses to write a
pool below a coverage floor rather than emitting a plausible-looking bad file.
"""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

from datasets import load_from_disk  # noqa: E402
from common import CACHE_DIR, paragraph_chunks  # noqa: E402
from e1_sae_gap_discovery import SEED  # noqa: E402

SRC = "dataset/id_hq/id_hq_data_dedup_filtered"
CAP_NEIGHBOR_DOCS = None      # matches e1_embed_cache
CAP_NEIGHBOR_CHUNKS = 40000
POOL_IN = CACHE_DIR / "gap_exemplar_pool_cbn_filtered.json"
POOL_OUT = CACHE_DIR / "gap_exemplar_pool_cbn_docs.json"
MAP_OUT = CACHE_DIR / "chunk_to_doc_ind.json"
RESULTS = ROOT / "autoresearch/experiments/results/phase40_document_donor_pool.json"
MIN_COVERAGE = 0.90


def rebuild_chunks_with_provenance():
    """Replay priority13's build_chunks, keeping (doc_index, chunk_ordinal).

    FIRST ATTEMPT WAS WRONG and the coverage guard caught it. I replayed
    e1_embed_cache.build_pool_chunks -- the shuffled, 40,000-chunk pool behind
    chunks_neighbor_ind.json. That replay was exact (40,000/40,000 positional match)
    but only 0.8% of the exemplar pool joined to it, because the _filtered pool
    descends from gap_exemplar_pool_cbn_full.json, which priority13_full_scale_gap
    _discovery built from a DIFFERENT chunk set: chunks_neighbor_ind_full.json,
    2,784,231 chunks over all 605,224 documents, in document order with no shuffle
    and no cap. That is what gets replayed here.

    THIRD CLAMP, found while tracing this. priority13b line 180 stores exemplars as
    `chunks_neighbor[gidx][:300]` -- a 300-CHARACTER slice of an already
    paragraph-level chunk. So the pool's ~99-word ceiling is a truncation of a
    truncation: document -> paragraph (max 1000 chars) -> stored prefix (300 chars).
    The join therefore matches on the same 300-char prefix, not on full chunk text.
    """
    ds = load_from_disk(str(ROOT / SRC))
    chunks, prov = [], []
    for i in range(len(ds)):
        cs = paragraph_chunks(ds[i]["text"])
        for k, c in enumerate(cs):
            chunks.append(c)
            prov.append((i, k, len(cs)))
    return ds, chunks, prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-doc-words", type=int, default=1200,
                    help="truncate stored source documents to this many words")
    ap.add_argument("--write", action="store_true",
                    help="write the enriched pool (default: validate only)")
    args = ap.parse_args()

    print("replaying chunk construction with provenance ...", flush=True)
    ds, chunks, prov = rebuild_chunks_with_provenance()
    print(f"  rebuilt {len(chunks):,} chunks")

    orig = json.loads((CACHE_DIR / "chunks_neighbor_ind_full.json").read_text())
    exact = sum(1 for a, b in zip(chunks, orig) if a == b)
    print(f"  positional match against chunks_neighbor_ind.json: "
          f"{exact:,}/{min(len(chunks), len(orig)):,} ({exact/max(1,min(len(chunks),len(orig))):.1%})")

    # Key on the SAME 300-char prefix priority13b stored, or nothing joins.
    chunk2doc = {}
    for c, (di, k, ntot) in zip(chunks, prov):
        chunk2doc.setdefault(c[:300], (di, k, ntot))

    print("loading exemplar pool ...", flush=True)
    pool = json.loads(POOL_IN.read_text())
    hits = sum(1 for p in pool if p["text"][:300] in chunk2doc)
    cov = hits / len(pool)
    print(f"  pool {len(pool):,} exemplars, joined to a source document: "
          f"{hits:,} ({cov:.1%})")

    src_words, chunk_words = [], []
    for p in pool[:200000]:
        m = chunk2doc.get(p["text"][:300])
        if not m:
            continue
        chunk_words.append(len(p["text"].split()))
        src_words.append(len(ds[m[0]]["text"].split()))
    res = {
        "exp": "phase40_document_donor_pool",
        "source_dataset": SRC, "source_docs": len(ds),
        "chunks_rebuilt": len(chunks),
        "positional_match_rate": round(exact / max(1, min(len(chunks), len(orig))), 4),
        "pool_size": len(pool), "joined": hits, "coverage": round(cov, 4),
        "chunk_words": {"median": statistics.median(chunk_words),
                        "mean": round(statistics.mean(chunk_words), 1),
                        "max": max(chunk_words)} if chunk_words else {},
        "source_doc_words": {"median": statistics.median(src_words),
                             "mean": round(statistics.mean(src_words), 1),
                             "max": max(src_words)} if src_words else {},
        "distinct_source_docs": len({chunk2doc[p["text"][:300]][0]
                                     for p in pool if p["text"][:300] in chunk2doc}),
    }
    if src_words:
        res["headroom_multiple"] = round(
            statistics.median(src_words) / max(1, statistics.median(chunk_words)), 2)

    print(f"\n  chunk donor words : median {res['chunk_words'].get('median')} "
          f"max {res['chunk_words'].get('max')}")
    print(f"  source doc words  : median {res['source_doc_words'].get('median')} "
          f"max {res['source_doc_words'].get('max')}")
    print(f"  headroom          : {res.get('headroom_multiple')}x longer donors")
    print(f"  distinct source documents behind the pool: {res['distinct_source_docs']:,}")

    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nwrote {RESULTS}")

    if cov < MIN_COVERAGE:
        print(f"\nREFUSING to write the enriched pool: coverage {cov:.1%} is below "
              f"the {MIN_COVERAGE:.0%} floor. A partial mapping would silently hand "
              f"wrong documents to some exemplars. Investigate before writing.")
        return
    if not args.write:
        print("\nvalidation only; pass --write to emit the enriched pool")
        return

    doc_words = {}
    out = []
    for p in pool:
        m0 = chunk2doc.get(p["text"][:300])
        if m0 and m0[0] not in doc_words:
            doc_words[m0[0]] = len(ds[m0[0]]["text"].split())
    for p in pool:
        m = chunk2doc.get(p["text"][:300])
        if not m:
            continue
        # Store the doc INDEX, not the doc text. 840,254 exemplars sit on only
        # 351,070 distinct documents, so inlining text would duplicate ~2.4x and
        # produce a multi-GB file; generation can look the document up by index.
        out.append({**p, "doc_index": m[0], "chunk_ordinal": m[1],
                    "doc_n_chunks": m[2],
                    "doc_words": doc_words[m[0]]})
    POOL_OUT.write_text(json.dumps(out, ensure_ascii=False))
    MAP_OUT.write_text(json.dumps(
        {c: v[0] for c, v in chunk2doc.items()}, ensure_ascii=False))
    print(f"wrote {POOL_OUT} ({len(out):,} exemplars with source documents)")


if __name__ == "__main__":
    main()
