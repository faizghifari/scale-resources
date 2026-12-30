#!/usr/bin/env python
"""Phase 53 (#69 audit): is the Javanese-augmented model writing CIREBONESE?

THE PROBLEM THIS EXISTS TO TEST. #69 is the programme's best result: adding ~38M real
Javanese tokens took OOD perplexity from 152.29 to 116.97, beating a 987M-token
synthetic corpus on 55% fewer tokens. #47's blind fluency judging then ranked the same
checkpoint LAST among the mixtures -- pooled 2.21, below mixC_full's 2.60 and even
below mixA_match's 2.48 -- with two judges agreeing (Spearman 0.755).

A clean explanation would be that the model learned to write JAVANESE. Javanese is
close enough to Cirebonese to lower perplexity on Cirebonese text while being wrong
enough that judges asked for Cirebonese mark it down.

WHY NO EXISTING CHECK WOULD HAVE CAUGHT THIS. lid_utils' own docstring says it:
GlotLID has no Cirebonese label, so the workspace approximates Cirebonese with the
JAVANESE labels (jv, jav, jv_Latn, jav_Latn). The language gate is therefore blind to
this failure by construction -- it would wave through pure Javanese as valid
Cirebonese. phase06's audit likewise reports only unknown/indonesian/balinese shares.
So the fluency judges are the only instrument in the programme that could have seen
it, which is a point in favour of #47's premise regardless of how this comes out.

THE TEST. Build DISCRIMINATIVE vocabularies from the real corpora -- words frequent in
real Javanese and absent from real Cirebonese, and vice versa -- then measure which
side each checkpoint's samples lean toward:

    jav_lean = jav_only_hits / (jav_only_hits + cbn_only_hits)

READ IT AGAINST THE CONTROLS, NEVER ALONE. Two anchors are scored the same way:
real Cirebonese validation text (should sit near the Cirebonese end) and real Javanese
(should sit near the Javanese end). They set the scale. A checkpoint's absolute score
means nothing; its position between the anchors, and its distance from the other
checkpoints, is the result.

WHAT WOULD FALSIFY THE HYPOTHESIS. If mixC_400M_jav sits with the other mixtures and
away from the Javanese anchor, then Javanese drift is NOT why the judges marked it
down, and the fluency/perplexity dissociation needs a different explanation -- which is
worth knowing too, because it would then point at the judges or at the eval rather than
at the corpus.
"""
import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
FIG = ROOT / "autoresearch/experiments/figures"
OUT = ROOT / "autoresearch/experiments/results/phase53_javanese_drift.json"

JAV = ROOT / "dataset/cpt/jav_clean_v3"
CBN = ROOT / "dataset/cpt/cbn_clean_v3_train"
CBN_VAL = ROOT / "dataset/eval/cbn_ood_clean"

WORD = re.compile(r"[a-zàéèêëìíîïòóôõöùúûüñçăěĕîôû']+", re.I)


def tokens(t):
    return WORD.findall((t or "").lower())


def corpus_counts(path, col_hint=None, limit=60000):
    from datasets import load_from_disk
    d = load_from_disk(str(path))
    if hasattr(d, "keys") and not hasattr(d, "column_names"):
        d = d[list(d.keys())[0]]
    col = col_hint
    if col is None:
        for c in ("text", "cirebonese", "javanese", "content"):
            if c in d.column_names:
                col = c
                break
    if col is None:
        col = d.column_names[0]
    n = min(limit, len(d))
    c = collections.Counter()
    docs = 0
    for t in d.select(range(n))[col]:
        toks = tokens(t)
        if not toks:
            continue
        docs += 1
        c.update(set(toks))          # document frequency, not token frequency
    return c, docs, col


def read_samples(p):
    """phase06 sample dumps are plain text with '---' separators between samples."""
    raw = p.read_text(encoding="utf-8", errors="replace")
    parts = [s.strip() for s in re.split(r"\n-{3,}\n", raw) if s.strip()]
    return parts or [raw]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-df", type=float, default=0.01,
                    help="min document frequency in the owning corpus")
    # A raw "absent from the other corpus" rule cannot work here: the real Cirebonese
    # corpus has 573 documents against Javanese's 60,000, so almost any common Javanese
    # word appears at least once on the Cirebonese side and gets excluded, while the
    # reverse rule excludes almost nothing. The first run produced 25 Javanese-only
    # words against 800 Cirebonese-only ones -- an artefact of corpus size, not of the
    # languages. A SMOOTHED DOCUMENT-FREQUENCY RATIO is scale-free and fixes it.
    ap.add_argument("--ratio", type=float, default=20.0,
                    help="min df ratio (smoothed) between owning and other corpus")
    ap.add_argument("--top", type=int, default=800)
    args = ap.parse_args()

    print("building discriminative vocabularies from the REAL corpora...")
    jc, jn, jcol = corpus_counts(JAV)
    cc, cn, ccol = corpus_counts(CBN)
    print(f"  javanese   {jn:6d} docs (col {jcol})")
    print(f"  cirebonese {cn:6d} docs (col {ccol})")

    def dfj(w):
        return (jc.get(w, 0) + 0.5) / (jn + 1)

    def dfc(w):
        return (cc.get(w, 0) + 0.5) / (cn + 1)

    jav_only, cbn_only = [], []
    for w in set(jc) | set(cc):
        if len(w) < 4:
            continue
        a, b = dfj(w), dfc(w)
        if a >= args.min_df and a / b >= args.ratio:
            jav_only.append((w, a / b))
        elif b >= args.min_df and b / a >= args.ratio:
            cbn_only.append((w, b / a))
    jav_only.sort(key=lambda x: -x[1])
    cbn_only.sort(key=lambda x: -x[1])
    # BALANCE THE TWO LISTS. jav_lean is a share of hits, so an asymmetric vocabulary
    # biases it directly -- 800 Cirebonese markers against 16 Javanese ones would push
    # every text toward the Cirebonese end no matter what it says. Truncating both to
    # the same length makes the metric symmetric; the binding constraint is the
    # Javanese side, because only 573 real Cirebonese documents exist (#28) and
    # "absent from Cirebonese" is only statistically meaningful for frequent words.
    k = min(len(jav_only), len(cbn_only), args.top)
    jav_only, cbn_only = jav_only[:k], cbn_only[:k]
    JV = {w for w, _ in jav_only}
    CV = {w for w, _ in cbn_only}
    print(f"  discriminative (balanced): {len(JV)} javanese-only, "
          f"{len(CV)} cirebonese-only words")
    print(f"  jav: {', '.join(w for w, _ in jav_only[:14])}")
    print(f"  cbn: {', '.join(w for w, _ in cbn_only[:14])}")
    if k < 12:
        print("\nVOCABULARIES TOO SMALL -- the two corpora are not separable at these "
              "thresholds.\nThat is itself informative (Cirebonese really is a Javanese "
              "variety), but this test\ncannot run. Loosen --min-df/--ratio or stop.")
        return

    def score(texts):
        j = c = 0
        n_docs = 0
        per = []
        for t in texts:
            tk = tokens(t)
            if not tk:
                continue
            n_docs += 1
            jj = sum(1 for w in tk if w in JV)
            cx = sum(1 for w in tk if w in CV)
            j += jj
            c += cx
            if jj + cx:
                per.append(jj / (jj + cx))
        return {"n_docs": n_docs, "jav_hits": j, "cbn_hits": c,
                "jav_lean": round(j / (j + c), 4) if (j + c) else None,
                "docs_with_marker": len(per),
                "mean_doc_jav_lean": round(sum(per) / len(per), 4) if per else None}

    rows = {}
    # anchors first -- they set the scale the checkpoints are read against
    from datasets import load_from_disk
    for name, path, col in (("ANCHOR_real_cirebonese", CBN_VAL, None),
                            ("ANCHOR_real_javanese", JAV, jcol)):
        d = load_from_disk(str(path))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        c = col or next((x for x in ("text", "cirebonese", "content")
                         if x in d.column_names), d.column_names[0])
        rows[name] = score(d.select(range(min(400, len(d))))[c])

    # THE CORPUS ITSELF, which turned out to matter far more than the samples.
    # Neither vocabulary was built from these texts, so this is out-of-sample in both
    # directions -- unlike the anchors, which are partly circular by construction
    # (each was derived from the corpus it scores). cbn_ood_clean is the honest
    # Cirebonese reference: held out, and never used to build the marker lists.
    import random as _r
    d = load_from_disk(str(ROOT / "dataset/synthetic_gen_parallel_clean"))["clean_v1"]
    idx = sorted(_r.Random(7).sample(range(len(d)), min(4000, len(d))))
    rows["CORPUS_armC_synthetic"] = score(d.select(idx)["cirebonese"])
    rows["CORPUS_real_cbn_train"] = score(
        load_from_disk(str(CBN))["text"])

    for p in sorted(FIG.glob("phase06_cbn_samples__*.txt")):
        rows[p.stem.replace("phase06_cbn_samples__", "")] = score(read_samples(p))

    res = {"exp": "phase53_javanese_drift",
           "params": {"min_df": args.min_df, "ratio": args.ratio,
                      "top": args.top},
           "vocab": {"jav_only": len(JV), "cbn_only": len(CV),
                     "jav_examples": [w for w, _ in jav_only[:40]],
                     "cbn_examples": [w for w, _ in cbn_only[:40]]},
           "fluency_reference_phase09b": {
               "cbn_gpt2__mixC_full": 2.60, "cbn_gpt2__mixC_100M": 2.50,
               "cbn_gpt2__mixA_match": 2.48, "cbn_gpt2__mixC_match": 2.42,
               "cbn_large__mixA_match": 2.23, "cbn_gpt2__mixC_400M_jav": 2.21,
               "cbn_gpt2__real_4x": 1.03, "human_ceiling": 4.04},
           "ood_ppl_reference": {"cbn_gpt2__mixC_400M_jav": 116.97,
                                 "cbn_gpt2__mixC_full": 152.29,
                                 "cbn_gpt2__mixC_match": 253.44,
                                 "cbn_gpt2__mixA_match": 231.91},
           "rows": rows}
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\n{'checkpoint':32s} {'docs':>5s} {'jav':>6s} {'cbn':>6s} "
          f"{'JAV LEAN':>9s} {'fluency':>8s} {'OOD ppl':>8s}")
    fl = res["fluency_reference_phase09b"]
    pp = res["ood_ppl_reference"]
    for k in (["ANCHOR_real_cirebonese", "ANCHOR_real_javanese"]
              + sorted(x for x in rows if not x.startswith("ANCHOR"))):
        v = rows[k]
        print(f"{k:32s} {v['n_docs']:>5d} {v['jav_hits']:>6d} {v['cbn_hits']:>6d} "
              f"{str(v['jav_lean']):>9s} {str(fl.get(k, '')):>8s} "
              f"{str(pp.get(k, '')):>8s}")
    a_c = rows["ANCHOR_real_cirebonese"]["jav_lean"]
    a_j = rows["ANCHOR_real_javanese"]["jav_lean"]
    print(f"\nSCALE: real Cirebonese {a_c}  ...  real Javanese {a_j}")
    jav = rows.get("cbn_gpt2__mixC_400M_jav", {}).get("jav_lean")
    full = rows.get("cbn_gpt2__mixC_full", {}).get("jav_lean")
    if jav is not None and full is not None and a_j != a_c:
        pos = (jav - a_c) / (a_j - a_c)
        posf = (full - a_c) / (a_j - a_c)
        print(f"  mixC_400M_jav sits {pos:.1%} of the way from Cirebonese to Javanese")
        print(f"  mixC_full     sits {posf:.1%}")
        if jav - full > 0.05:
            print("\n  -> DRIFT CONFIRMED: the Javanese-augmented model leans measurably "
                  "more Javanese than\n     the synthetic-only model. That is a coherent "
                  "reason for it to win on Cirebonese\n     perplexity and lose on "
                  "Cirebonese fluency, and #69 must be qualified accordingly.")
        else:
            print("\n  -> NOT DRIFT: the two sit together on this axis, so Javanese "
                  "vocabulary does not\n     explain the fluency gap. The dissociation "
                  "needs another explanation -- look at the\n     judges or the eval, not "
                  "the corpus.")
    print("\nPHASE53 COMPLETE")


if __name__ == "__main__":
    main()
