#!/usr/bin/env python
"""Phase 44 (#35): is the Arm C corpus hiding Indonesian *inside* its documents?

THE LESSON BEING APPLIED. #35 found that 19.2% of ban_clean_v5_train was BASAbali
Virtual Library material interleaving three languages under "In English:/In
Indonesian:/In Balinese:" labels. The Indonesian survived every filter because the
Indonesian-dominance check scores WHOLE DOCUMENTS, and the Balinese spans balanced
the Indonesian ones out. phase02q fixed that corpus. The LESSON was recorded and never
applied anywhere else: document-level language metrics are structurally blind to
interleaving.

WHY THE ARM C CORPUS IS THE RIGHT PLACE TO APPLY IT. It is 987M tokens, it is the
headline result of the whole programme, and it was produced by a model that was shown
Indonesian text and told to write Cirebonese about the same topic without translating
it. That is precisely the setup where a document can come back half-Indonesian while
still scoring acceptably as a whole. Every filter it passed -- s_lexicon, GlotLID, the
post-hoc gate -- is a whole-document metric, so none of them could have seen it.

WHAT THIS MEASURES. Each sampled document is split into sentence-level segments and
each segment is scored INDEPENDENTLY:
    s_cbn = target-lexicon coverage for Cirebonese
    s_ind = Indonesian->target lexicon coverage (the same IND_LEX phase02m used)
A segment is called Indonesian-leaning when s_ind - s_cbn >= IND_DOM_DELTA, the same
threshold phase02m applied at document level. The document-level score is computed too,
so the two can be compared directly -- that difference IS the blindness being tested.

WHAT WOULD COUNT AS A PROBLEM. If a meaningful share of documents pass at document
level while containing a substantial token mass of Indonesian-leaning segments, then
the corpus carries hidden Indonesian exactly as ban_clean_v5 did, and the headline
result rests on a corpus with an uncounted contaminant. If segment-level and
document-level agree, that is a real robustness claim worth stating in the write-up.

NOTE ON THE INSTRUMENT. s_lexicon is a weak proxy for human quality judgement
(#25: r about 0.12-0.17 against annotators) and must not be read as a quality score.
It is used here for the one thing it is actually good at -- telling Indonesian
vocabulary from Cirebonese vocabulary -- which is a lexical question, not a fluency
one.
"""
import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

from datasets import load_from_disk  # noqa: E402
from lexicon_utils import tokenize, target_lexicon, idn_to_target  # noqa: E402

ARMC = ROOT / "dataset/synthetic_gen_parallel_clean"
REAL = ROOT / "dataset/cpt/cbn_expanded_v4_train"
OUT = ROOT / "autoresearch/experiments/results/phase44_interleaving_check.json"

IND_LEX = set(idn_to_target("cirebonese"))
CBN_LEX = set(target_lexicon("cirebonese"))
IND_DOM_DELTA = 0.15          # same threshold phase02m used at document level
MIN_SEG_WORDS = 5
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def lex_score(text, lex):
    ws = [w.lower() for w in tokenize(text)]
    return sum(1 for w in ws if w in lex) / len(ws) if ws else 0.0


def segments(text):
    return [s.strip() for s in SENT_SPLIT.split(text)
            if len(s.split()) >= MIN_SEG_WORDS]


def analyse(text):
    segs = segments(text)
    if not segs:
        return None
    doc_ind, doc_cbn = lex_score(text, IND_LEX), lex_score(text, CBN_LEX)
    rows = []
    for s in segs:
        si, sc = lex_score(s, IND_LEX), lex_score(s, CBN_LEX)
        rows.append({"w": len(s.split()), "ind_lean": (si - sc) >= IND_DOM_DELTA})
    tot_w = sum(r["w"] for r in rows)
    bad_w = sum(r["w"] for r in rows if r["ind_lean"])
    return {
        "n_segments": len(rows),
        "doc_ind_dominant": (doc_ind - doc_cbn) >= IND_DOM_DELTA,
        "n_ind_segments": sum(1 for r in rows if r["ind_lean"]),
        "seg_share": sum(1 for r in rows if r["ind_lean"]) / len(rows),
        "token_share": bad_w / tot_w if tot_w else 0.0,
        "words": tot_w,
    }


def summarise(name, texts):
    rows = [a for a in (analyse(t) for t in texts) if a]
    n = len(rows)
    doc_flagged = sum(1 for r in rows if r["doc_ind_dominant"])
    any_seg = sum(1 for r in rows if r["n_ind_segments"] > 0)
    hidden = sum(1 for r in rows if not r["doc_ind_dominant"] and r["token_share"] >= 0.20)
    tot_w = sum(r["words"] for r in rows)
    bad_w = sum(int(r["token_share"] * r["words"]) for r in rows)
    out = {
        "n_docs": n,
        "median_segments_per_doc": statistics.median([r["n_segments"] for r in rows]) if rows else 0,
        "docs_flagged_at_DOCUMENT_level": doc_flagged,
        "docs_with_any_indonesian_segment": any_seg,
        "docs_with_>=20pct_indonesian_tokens_but_passing_at_doc_level": hidden,
        "corpus_token_share_indonesian_leaning": round(bad_w / tot_w, 4) if tot_w else None,
        "seg_share_quantiles": {},
    }
    ss = sorted(r["token_share"] for r in rows)
    if ss:
        for q in (50, 75, 90, 95, 99):
            out["seg_share_quantiles"][f"p{q}"] = round(ss[min(len(ss) - 1, q * len(ss) // 100)], 4)
    print(f"\n=== {name}  n={n:,}")
    print(f"  flagged by the DOCUMENT-level check      : {doc_flagged:,} ({doc_flagged/max(1,n):.1%})")
    print(f"  containing ANY Indonesian-leaning segment: {any_seg:,} ({any_seg/max(1,n):.1%})")
    print(f"  HIDDEN (>=20% Indonesian tokens, passes at doc level): "
          f"{hidden:,} ({hidden/max(1,n):.1%})")
    print(f"  corpus token share Indonesian-leaning    : {out['corpus_token_share_indonesian_leaning']}")
    print(f"  per-doc Indonesian token share quantiles : {out['seg_share_quantiles']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8000)
    args = ap.parse_args()

    rng = random.Random(1717)
    c = load_from_disk(str(ARMC))["clean_v1"]
    idx = rng.sample(range(len(c)), min(args.n, len(c)))
    sub = c.select(sorted(idx))
    res = {"exp": "phase44_interleaving_check",
           "ind_dom_delta": IND_DOM_DELTA, "min_seg_words": MIN_SEG_WORDS,
           "armC_synthetic": summarise("Arm C synthetic (trained corpus)",
                                       sub["cirebonese"])}
    # Real Cirebonese is the control: whatever rate IT shows is the floor, because
    # the lexicons overlap and some Indonesian-looking segments are simply shared
    # vocabulary. Without this the synthetic number has no reference point.
    real = load_from_disk(str(REAL))
    res["real_cirebonese_control"] = summarise("real Cirebonese (control)", real["text"])
    # And the Indonesian sources, as the ceiling -- what "fully Indonesian" scores.
    res["indonesian_source_ceiling"] = summarise("Indonesian sources (ceiling)",
                                                 sub["indonesian"][:2000])
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
