#!/usr/bin/env python
"""Phase 56b: rescore phase56 with a metric that can actually move.

WHY THIS EXISTS. phase56's primary metric was phase53's balanced 23-vs-23 marker
vocabulary. On 100 encyclopedic documents of ~62 words it recorded ZERO Cirebonese
hits in EVERY arm, including base -- so jav_lean was pinned at 1.0000 by construction
and reported "no change" no matter what the generator did. Reading the texts shows the
opposite of no change:

    base   "Kimia laktosa IKU sejenis disakarida SING ngandhut ... KARO gula LIYANE,
            NANGING ..."                                            -> plain Javanese
    block  "ISUN nginget Kojima Engineering, SATUNGGAL konstruktor ... mundhun TENG
            lomba GP Jepang ... JARE SIRA, tim NIKU diadegna TENG taun 1976"

phase53's list was built to separate two large real CORPORA, where rare literary forms
(wacaen, sesampune, wiralodra, sepinggire) have room to appear. It is the wrong
instrument for 100 short documents. That is a measurement defect, not a null result,
and publishing the null would have been wrong.

THE FIX. Build the discriminative vocabulary the same way phase53 did -- smoothed
document-frequency ratio, balanced list lengths so a share metric is not biased by an
asymmetric vocabulary -- but keep MANY more markers per side, so the denominator
survives a short document. Then rescore the texts already on disk. No new generation,
no new spend.

HELD OUT, STILL. Every one of the 36 words phase56 injected is removed from the
Cirebonese side before scoring, and the prompt never named a Javanese word at all. So
both sides of the ratio remain words the generator was never told to write. The count
of removed markers is reported; if it were large relative to the list, the metric would
be leaning on the prompt and the result would not stand.

THE ANCHORS ARE MANDATORY. A jav_lean has no meaning without them. Real Cirebonese and
real Javanese are scored on the SAME vocabulary in the same run, and every arm is read
as a position between them.

Writes: experiments/results/phase56b_rescore.json
"""
import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))
from phase56_function_word_probe import BLOCK  # noqa: E402

RAW = ROOT / "autoresearch/experiments/results/phase56_function_word__openai_gpt_oss_120b.jsonl"
OUT = ROOT / "autoresearch/experiments/results/phase56b_rescore.json"
JAV = ROOT / "dataset/cpt/jav_clean_v3"
CBN = [ROOT / "dataset/cpt/cbn_clean_v3_train", ROOT / "dataset/eval/cbn_ood_clean"]
IDN = ROOT / "dataset/cpt/id_valid_hq_5000"

WORD = re.compile(r"[a-zàéèêëìíîïòóôõöùúûüñçăěĕîôû']+", re.I)


def tokens(t):
    return WORD.findall((t or "").lower())


def load(paths, limit):
    from datasets import load_from_disk
    texts = []
    for p in ([paths] if isinstance(paths, Path) else paths):
        d = load_from_disk(str(p))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        col = next((c for c in ("text", "cirebonese", "javanese", "content")
                    if c in d.column_names), d.column_names[0])
        texts += list(d.select(range(min(limit, len(d))))[col])
    return texts


def df_of(texts):
    c = collections.Counter()
    for t in texts:
        for w in set(tokens(t)):
            c[w] += 1
    return c, len(texts)


def build_vocab(jc, jn, cc, cn, min_df, ratio, top, exclude, ic=None, inn=0):
    """ic/inn: Indonesian document frequencies and doc count, for the SECOND SCREEN.

    Without it the Cirebonese side fills up with yang/dengan/pada/dari/dalam/tidak --
    plain Indonesian, admitted because it is rare in Javanese and common in the real
    Cirebonese corpus, which carries a lot of Indonesian. That was measured: the first
    run of this script put exactly those words at the top of the list and dragged the
    real-Javanese anchor down to 0.848, because Javanese text contains some Indonesian
    too. A jav_lean built on that vocabulary is partly an Indonesian-ness score, and
    the base-vs-block difference could not be read as a Javanese-vs-Cirebonese move.
    """
    def rj(w):
        return (jc.get(w, 0) + 0.5) / (jn + 1)

    def rc(w):
        return (cc.get(w, 0) + 0.5) / (cn + 1)

    jav, cbn = [], []
    for w in set(jc) | set(cc):
        if len(w) < 4:
            continue
        a, b = rj(w), rc(w)
        if a >= min_df and a / b >= ratio:
            jav.append((w, a))
        elif b >= min_df and b / a >= ratio:
            if w in exclude:
                continue
            if ic is not None:
                ri = (ic.get(w, 0) + 0.5) / (inn + 1)
                if ri * 4 >= b:      # as common in Indonesian as in Cirebonese
                    continue
            cbn.append((w, b))
    jav.sort(key=lambda x: -x[1])
    cbn.sort(key=lambda x: -x[1])
    # BALANCE. jav_lean is a share of hits, so an asymmetric vocabulary biases it
    # directly -- this is the same trap phase53 hit and fixed the same way.
    k = min(len(jav), len(cbn), top)
    return [w for w, _ in jav[:k]], [w for w, _ in cbn[:k]]


def score(texts, jav, cbn):
    js, cs = set(jav), set(cbn)
    jh = ch = 0
    withm = 0
    for t in texts:
        tc = collections.Counter(tokens(t))
        a = sum(v for w, v in tc.items() if w in js)
        b = sum(v for w, v in tc.items() if w in cs)
        jh += a
        ch += b
        withm += 1 if (a + b) else 0
    return {"n_docs": len(texts), "jav_hits": jh, "cbn_hits": ch,
            "jav_lean": round(jh / (jh + ch), 4) if (jh + ch) else None,
            "docs_with_marker": withm,
            "marker_coverage": round(withm / len(texts), 3) if texts else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40000)
    ap.add_argument("--min-df", type=float, default=0.004)
    ap.add_argument("--ratio", type=float, default=8.0)
    ap.add_argument("--top", type=int, default=400)
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    exclude = {c for c, _ in BLOCK}
    jt = load(JAV, a.limit)
    ct = load(CBN, a.limit)
    jc, jn = df_of(jt)
    cc, cn = df_of(ct)
    ic, inn = df_of(load(IDN, a.limit))
    jav, cbn = build_vocab(jc, jn, cc, cn, a.min_df, a.ratio, a.top, exclude, ic, inn)
    # How many Cirebonese markers the block would have supplied, had they not been cut.
    _, cbn_unfiltered = build_vocab(jc, jn, cc, cn, a.min_df, a.ratio, a.top, set(), ic, inn)
    removed = sorted(set(cbn_unfiltered) - set(cbn))
    print(f"vocabulary: {len(jav)} javanese / {len(cbn)} cirebonese markers "
          f"(balanced); {len(removed)} cirebonese markers removed because the prompt "
          f"named them: {removed}")
    print(f"  jav sample: {jav[:14]}")
    print(f"  cbn sample: {cbn[:14]}")

    rows = [json.loads(l) for l in open(a.raw, encoding="utf-8")]
    res = {"exp": "phase56b_rescore",
           "params": {"min_df": a.min_df, "ratio": a.ratio, "top": a.top},
           "vocab": {"n_per_side": len(jav), "jav": jav[:60], "cbn": cbn[:60],
                     "removed_because_prompt_named_them": removed},
           "anchors": {}, "per_arm": {}}

    res["anchors"]["real_cirebonese"] = score(ct[:2000], jav, cbn)
    res["anchors"]["real_javanese"] = score(jt[:2000], jav, cbn)

    for arm in ("base", "block", "block_shot"):
        a_rows = [r for r in rows if r["arm"] == arm and not r.get("error")]
        # block_shot is reported but flagged: 85 of its 100 replies came back under
        # MIN_CHARS, the max_tokens/reasoning truncation documented in FINDINGS 8g.
        usable = [r for r in a_rows if not r.get("too_short")]
        s = score([r["text"] for r in usable], jav, cbn)
        s["n_requested"] = len(a_rows)
        s["n_too_short"] = sum(1 for r in a_rows if r.get("too_short"))
        s["pass_rate"] = round(sum(1 for r in a_rows if r.get("passed")) / len(a_rows), 4)
        s["mean_s_lexicon"] = round(statistics.mean([r.get("s_lexicon", 0) for r in a_rows]), 4)
        s["median_words_usable"] = (statistics.median([r["n_words"] for r in usable])
                                    if usable else 0)
        res["per_arm"][arm] = s

    # PAIRED on donor, base vs block, restricted to donors where both replies are usable
    # and at least one marker fires in each. Unpaired arm comparisons are what inverted
    # phase50; this programme pairs by default now.
    by = {(r["arm"], r["i"]): r for r in rows if not r.get("error") and not r.get("too_short")}
    js, cs = set(jav), set(cbn)

    def lean(t):
        tc = collections.Counter(tokens(t))
        x = sum(v for w, v in tc.items() if w in js)
        y = sum(v for w, v in tc.items() if w in cs)
        return (x / (x + y)) if (x + y) else None

    for arm in ("block", "block_shot"):
        w = l = t = 0
        deltas = []
        for k in range(400):
            p, q = by.get(("base", k)), by.get((arm, k))
            if not p or not q:
                continue
            lp, lq = lean(p["text"]), lean(q["text"])
            if lp is None or lq is None:
                continue
            deltas.append(lq - lp)
            if lq < lp:
                w += 1
            elif lq > lp:
                l += 1
            else:
                t += 1
        res.setdefault("paired_by_donor", {})[arm] = {
            "donors_compared": w + l + t, "more_cirebonese": w, "more_javanese": l,
            "tied": t,
            "mean_delta_jav_lean": round(statistics.mean(deltas), 4) if deltas else None,
        }

    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\n{'row':22s}{'docs':>7s}{'jav':>8s}{'cbn':>8s}{'jav_lean':>10s}{'cover':>8s}")
    for k, v in res["anchors"].items():
        print(f"{'ANCHOR '+k:22s}{v['n_docs']:>7d}{v['jav_hits']:>8d}{v['cbn_hits']:>8d}"
              f"{(v['jav_lean'] if v['jav_lean'] is not None else float('nan')):>10.4f}"
              f"{(v['marker_coverage'] or 0):>8.2f}")
    for k, v in res["per_arm"].items():
        print(f"{k:22s}{v['n_docs']:>7d}{v['jav_hits']:>8d}{v['cbn_hits']:>8d}"
              f"{(v['jav_lean'] if v['jav_lean'] is not None else float('nan')):>10.4f}"
              f"{(v['marker_coverage'] or 0):>8.2f}")
    print()
    for k, v in (res.get("paired_by_donor") or {}).items():
        print(f"  paired {k:11s} more-cirebonese {v['more_cirebonese']} / "
              f"more-javanese {v['more_javanese']} / tied {v['tied']}  "
              f"mean delta {v['mean_delta_jav_lean']}")
    print("\nPHASE56B COMPLETE")


if __name__ == "__main__":
    main()
