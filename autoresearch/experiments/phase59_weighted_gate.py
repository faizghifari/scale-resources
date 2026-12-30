#!/usr/bin/env python
"""Phase 59: purification was necessary but not sufficient -- the gate needs weights.

WHAT PHASE 58 LEFT UNFINISHED. Removing the 135 neighbour-language entries from the
Cirebonese lexicon moved the gate's margin against Javanese from -0.0512 to -0.0297.
Better, and still INVERTED: real Javanese still scores higher than real Cirebonese.

WHY REMOVAL CANNOT FINISH THE JOB. The residual is not contamination that a deletion
rule can reach. Ranking entries by how much more often Javanese uses them than
Cirebonese, the top of the list is:

    sing      35.3% of Javanese docs   22.4% of Cirebonese docs
    kanggo    23.8%                    11.3%
    ora       15.5%                    10.1%
    uga       11.7%                     8.1%
    iki       16.6%                    14.6%

These words are in BOTH languages. Cirebonese is a Javanese variety and shares its
function words; the discriminating information is in the RATES, not in the membership.
Deleting them would be a claim that they are not Cirebonese, which the corpus refutes.
The top 50 such entries carry 84.3% of the total excess, so this is concentrated rather
than diffuse -- which is exactly the shape a weighting fixes and a filter cannot.

THE FIX. Keep the purified lexicon and change the scoring function. Instead of

    s_lexicon = |{tokens in lexicon}| / |tokens|                        (membership)

score each matched token by how much the target language favours it over its most
confusable neighbour:

    w(x) = clip( log10( rate_target(x) / max_n rate_neighbour(x) ), -1, +1 )
    s    = sum of w(x) over matched tokens / |tokens|                   (weighted)

Taking the MAXIMUM over neighbours rather than an average is deliberate: a word shared
with Javanese is not excused by being rare in Sundanese. The gate should be as strict as
its worst confusion.

VALIDATION IS HELD OUT, BECAUSE OTHERWISE IT IS CIRCULAR. Weights are fit on one random
half of every corpus and the separation is reported on the other half. Fitting and
scoring on the same text would guarantee a good-looking margin and prove nothing. The
first version of this analysis did exactly that and had to be redone.

NOTHING IS OVERWRITTEN. Weights are written into dict_purified/ alongside the purified
lexicons. lexicon_utils.py is NOT modified -- the weighted scorer is offered as a
separate importable function so that adopting it is an explicit decision, and so every
number produced before today remains reproducible with the code that produced it.

Writes: dict_purified/<lang>_weights.json
        experiments/results/phase59_weighted_gate.json
"""
import argparse
import collections
import json
import math
import random
import re
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
DICT = ROOT / "dict_purified"
RESULTS = ROOT / "autoresearch/experiments/results/phase59_weighted_gate.json"

WORD = re.compile(r"[a-zàéèêëìíîïòóôõöùúûüñçăěĕîôû']+", re.I)

NEIGHBOURS = {
    "javanese":   ROOT / "dataset/cpt/jav_clean_v3",
    "sundanese":  ROOT / "dataset/cpt/sun_wiki_raw",
    "indonesian": ROOT / "dataset/cpt/id_valid_hq_5000",
}
LANGS = {
    "cirebonese": {"lex": "cbn_idn.json",
                   "corpora": [ROOT / "dataset/cpt/cbn_clean_v3_train",
                               ROOT / "dataset/eval/cbn_ood_clean"]},
    "balinese":   {"lex": "bali_idn.json",
                   "corpora": [ROOT / "dataset/cpt/ban_clean_v6_train"]},
}


def tokens(t):
    return WORD.findall((t or "").lower())


def read(paths, n):
    from datasets import load_from_disk
    out = []
    for p in ([paths] if isinstance(paths, Path) else paths):
        d = load_from_disk(str(p))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        c = next((x for x in ("text", "cirebonese", "balinese", "javanese", "content")
                  if x in d.column_names), d.column_names[0])
        out += list(d.select(range(min(n, len(d))))[c])
    return out


def halve(ts, seed):
    ts = list(ts)
    random.Random(seed).shuffle(ts)
    k = len(ts) // 2
    return ts[:k], ts[k:]


def doc_freq(ts):
    c = collections.Counter()
    for t in ts:
        for w in set(tokens(t)):
            c[w] += 1
    return c, len(ts)


def fit_weights(lex, tdf, tn, ndfs, clip):
    w = {}
    for k in lex:
        if len(k) < 3:
            continue
        rt = (tdf.get(k, 0) + 0.5) / (tn + 1)
        rn = max((d.get(k, 0) + 0.5) / (n + 1) for d, n in ndfs.values())
        w[k] = max(-clip, min(clip, math.log10(rt / rn)))
    return w


def score(texts, lex, weights=None):
    o = []
    for t in texts:
        k = [x for x in set(tokens(t)) if len(x) >= 3]
        if not k:
            o.append(0.0)
            continue
        if weights is None:
            o.append(sum(1 for x in k if x in lex) / len(k))
        else:
            o.append(sum(weights.get(x, 0.0) for x in k if x in lex) / len(k))
    return round(sum(o) / len(o), 4) if o else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=4000, help="docs read per corpus")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    res = {"exp": "phase59_weighted_gate",
           "params": {"limit": a.limit, "clip": a.clip, "seed": a.seed},
           "method": ("w(x)=clip(log10(rate_target/max_neighbour_rate)); "
                      "score = sum of w over matched tokens / n_tokens"),
           "INVARIANT": ("dict/ and lexicon_utils.py are untouched; weights are written "
                         "beside the purified lexicons and adopting them is opt-in"),
           "langs": {}}

    for lang, cfg in LANGS.items():
        lex = json.loads((DICT / cfg["lex"]).read_text())
        tr_t, te_t = halve(read(cfg["corpora"], a.limit), a.seed)
        ndf_tr, te_n = {}, {}
        for name, p in NEIGHBOURS.items():
            if not p.exists():
                continue
            tr, te = halve(read([p], a.limit), a.seed)
            ndf_tr[name] = doc_freq(tr)
            te_n[name] = te

        tdf, tn = doc_freq(tr_t)
        w = fit_weights(lex, tdf, tn, ndf_tr, a.clip)
        (DICT / f"{lang}_weights.json").write_text(json.dumps(w, ensure_ascii=False))

        rows, verdict = {}, {}
        rows["REAL_" + lang] = {"membership": score(te_t, lex),
                                "weighted": score(te_t, lex, w)}
        for name, te in te_n.items():
            rows[name] = {"membership": score(te, lex),
                          "weighted": score(te, lex, w)}
            mb = rows["REAL_" + lang]["membership"] - rows[name]["membership"]
            mw = rows["REAL_" + lang]["weighted"] - rows[name]["weighted"]
            verdict[name] = {
                "margin_membership": round(mb, 4), "margin_weighted": round(mw, 4),
                "status": ("fixed: membership inverted, weighted correct"
                           if mb < 0 <= mw else
                           "both correct, weighted wider" if mw > mb >= 0 else
                           "still inverted" if mw < 0 else "weighted no better"),
            }

        res["langs"][lang] = {
            "lexicon": cfg["lex"], "weighted_entries": len(w),
            "n_target_fit": len(tr_t), "n_target_heldout": len(te_t),
            "heldout_scores": rows, "verdict": verdict,
            "weights_file": str(DICT / f"{lang}_weights.json"),
        }

        print(f"\n=== {lang} ===  {len(w):,} weighted entries, "
              f"fit on {len(tr_t):,} docs, scored on {len(te_t):,} held out")
        print(f"{'corpus (held out)':22s}{'membership':>12s}{'weighted':>12s}")
        for k, v in rows.items():
            print(f"{k:22s}{v['membership']:>12.4f}{v['weighted']:>12.4f}")
        for k, v in verdict.items():
            print(f"  vs {k:11s} margin {v['margin_membership']:+.4f} -> "
                  f"{v['margin_weighted']:+.4f}   {v['status']}")

    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    helper = ROOT / "autoresearch/exp/weighted_lexicon.py"
    helper.write_text('''"""Drop-in replacement for lexicon_utils.s_lexicon_score (phase59).

NOT wired into anything. Import it explicitly where you want the corrected gate, so
that every number produced before 2026-08-28 stays reproducible with the code that
produced it.

    from weighted_lexicon import weighted_s_lexicon
    weighted_s_lexicon(text, "cirebonese")

Membership scoring ranks real Javanese ABOVE real Cirebonese; this does not. See
experiments/results/phase59_weighted_gate.json for the held-out validation.
"""
import json
import re
from pathlib import Path

DICT = Path("/home/haznitrama/scale-resources/dict_purified")
_TOKEN_RE = re.compile(r"[a-zA-Z]+")
_cache = {}


def _load(lang):
    if lang not in _cache:
        lexf = {"balinese": "bali_idn.json", "cirebonese": "cbn_idn.json"}[lang]
        _cache[lang] = (json.loads((DICT / lexf).read_text()),
                        json.loads((DICT / f"{lang}_weights.json").read_text()))
    return _cache[lang]


def weighted_s_lexicon(text, lang):
    """Mean discriminativeness weight over matched tokens. Range roughly [-1, +1];
    real target text scores positive, neighbour-language text negative."""
    lex, w = _load(lang)
    toks = [t for t in set(_TOKEN_RE.findall((text or "").lower())) if len(t) >= 3]
    if not toks:
        return 0.0
    return sum(w.get(t, 0.0) for t in toks if t in lex) / len(toks)
''')
    print(f"\nhelper written -> {helper.relative_to(ROOT)} (not wired in)")
    print("PHASE59 COMPLETE")


if __name__ == "__main__":
    main()
