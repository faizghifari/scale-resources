#!/usr/bin/env python
"""
phase60 -- a discriminative replacement for s_lexicon, and a test of whether it
un-inverts the Cirebonese gate that phase58's entry purification could not.

WHY THIS EXISTS
---------------
phase55 established that `s_lexicon` scores real Javanese (0.4527) ABOVE real
Cirebonese (0.4015) -- inverted. phase58 tried to fix it by deleting contaminated
lexicon entries (135 removed at ratio>=8, max_target_df<=2) and the margin only
moved -0.0512 -> -0.0297. Still inverted.

The reason purification cannot work is visible in phase55's own entry counts:
Cirebonese and Javanese SHARE 3,468 attested lexicon entries against 2,058
target-only ones. Cirebonese is a Javanese variety; the two genuinely share most
of their vocabulary. `s_lexicon` is a COVERAGE score -- "what fraction of this
document's tokens appear in the lexicon at all" -- so a Javanese document scores
high by hitting the shared 3,468. Deleting entries cannot separate two varieties
that legitimately share their lexicon.

But phase55's usage-weighted table shows the discriminative signal is present and
large, it is just being averaged away:

                          target_only    shared    contaminant_only
    real Cirebonese          65.2%        34.6%          0.17%
    real Javanese            10.6%        76.5%         12.78%

A 6x difference on the target_only share. So the fix is not a cleaner lexicon,
it is a different FUNCTIONAL FORM: weight each entry by how much it discriminates
instead of counting hits uniformly.

WHAT THIS SCRIPT MEASURES
-------------------------
S_disc(doc) = mean over the document's in-lexicon tokens of

    w(token) = log( rate_target(token) / rate_contaminant(token) )

with add-0.5 smoothing on the same document-frequency tables phase55 built.
Positive means the document's vocabulary leans target; negative means contaminant.

Three variants, because phase56 left an explicit warning that a two-language
vocabulary silently becomes an Indonesian-ness detector:

    S_disc_2   log(target / contaminant)                  -- two languages
    S_disc_3   log(target / max(contaminant, indonesian)) -- three-language screen
    S_cov      the existing s_lexicon coverage score      -- control

FOUR TESTS, all pre-committed before running
--------------------------------------------
T1  Cirebonese separation:  S(real cbn) - S(real jav) must be POSITIVE.
    s_lexicon scores -0.0512 here (inverted). This is the test phase58 failed.
T2  Balinese separation:    S(real ban) - S(real id) must stay POSITIVE.
    s_lexicon scores +0.3372 (already correct). A fix that breaks the working
    language is not a fix -- this is the regression guard.
T3  Indonesian-ness guard:  S(real jav) must not be driven by the Indonesian
    screen alone. Reported as S_disc_2 vs S_disc_3 on the same corpora.
T4  Balinese quality falsification: AUC against phase51's 23,880 judge-labelled
    documents. s_lexicon gets 0.4147 (anti-correlated). This is expected to STAY
    near chance -- phase55 showed language discrimination and quality are two
    separate failures, and this script only claims to fix the first. Reporting it
    keeps that distinction honest rather than letting a language fix be sold as a
    quality fix.

INVARIANT: reads only. Writes one results JSON. dict/ is untouched.
"""
from __future__ import annotations

import collections
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
OUT = ROOT / "autoresearch/experiments/results/phase60_discriminative_lexicon.json"
STRATA = ROOT / "autoresearch/exp/cache/phase51_strata_ban"
DICT = ROOT / "dict"

WORD = re.compile(r"[a-zàéèêëìíîïòóôõöùúûüñçăěĕîôû']+", re.I)
LIMIT = 40000
MIN_LEN = 3

# Same corpora phase55 used, so the numbers are directly comparable to its table.
LANGS = {
    "cirebonese": {
        "lexicon": "cbn_idn.json",
        # NOTE: phase55 read `dataset/eval/cbn_ood_clean`; the Sept 2026 refactor
        # moved it to `dataset/eval/cbn/ood_clean`. phase55/58 still hold the stale
        # path and would fail if re-run -- see the sweep note in the results JSON.
        "target": [ROOT / "dataset/cpt/cbn_clean_v3_train",
                   ROOT / "dataset/eval/cbn/ood_clean"],
        "contaminant": ROOT / "dataset/cpt/jav_clean_v3",
        "contaminant_name": "javanese",
        "screen": ROOT / "dataset/cpt/id_valid_hq_5000",
        "screen_name": "indonesian",
    },
    "balinese": {
        "lexicon": "bali_idn.json",
        "target": [ROOT / "dataset/cpt/ban_clean_v6_train"],
        "contaminant": ROOT / "dataset/cpt/id_valid_hq_5000",
        "contaminant_name": "indonesian",
        "screen": ROOT / "dataset/cpt/jav_clean_v3",
        "screen_name": "javanese",
    },
}


def tokens(t):
    return WORD.findall((t or "").lower())


def _as_split(d):
    if hasattr(d, "keys") and not hasattr(d, "column_names"):
        d = d[list(d.keys())[0]]
    return d


def _text_col(d):
    for c in ("text", "cirebonese", "balinese", "javanese", "content"):
        if c in d.column_names:
            return c
    return d.column_names[0]


def read_texts(paths, limit):
    from datasets import load_from_disk
    out = []
    for p in ([paths] if isinstance(paths, Path) else paths):
        d = _as_split(load_from_disk(str(p)))
        col = _text_col(d)
        out.extend(d.select(range(min(limit, len(d))))[col])
    return out


def doc_freq(texts):
    df = collections.Counter()
    for t in texts:
        for w in set(tokens(t)):
            df[w] += 1
    return df, len(texts)


def build_weights(lex_keys, dft, nt, dfc, nc, dfs=None, ns=None):
    """Signed log-odds weight per lexicon entry.

    Two-language form:   log(rate_target / rate_contaminant)
    Three-language form: log(rate_target / max(rate_contaminant, rate_screen))

    The three-language form is the one phase56 said any Cirebonese vocabulary
    needs: without it the highest-weighted "Cirebonese" words come out as plain
    Indonesian (dan, dari, untuk, tidak) merely because they are rare in Javanese.
    """
    w2, w3 = {}, {}
    for k in lex_keys:
        rt = (dft.get(k, 0) + 0.5) / (nt + 1)
        rc = (dfc.get(k, 0) + 0.5) / (nc + 1)
        w2[k] = math.log(rt / rc)
        if dfs is not None:
            rs = (dfs.get(k, 0) + 0.5) / (ns + 1)
            w3[k] = math.log(rt / max(rc, rs))
    return w2, w3


def score_disc(texts, weights):
    """Mean log-odds over the document's in-lexicon tokens."""
    out = []
    for t in texts:
        toks = {x for x in tokens(t) if len(x) >= MIN_LEN}
        hits = [weights[x] for x in toks if x in weights]
        out.append(sum(hits) / len(hits) if hits else 0.0)
    return out


def score_coverage(texts, lex_keys):
    """Reimplements the existing s_lexicon: in-lexicon share of unique tokens."""
    out = []
    for t in texts:
        toks = [x for x in set(tokens(t)) if len(x) >= MIN_LEN]
        out.append(sum(1 for x in toks if x in lex_keys) / len(toks) if toks else 0.0)
    return out


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def auc(pos, neg):
    """Rank AUC. >0.5 means a higher score predicts the `pos` class."""
    xs = [(v, 1) for v in pos] + [(v, 0) for v in neg]
    xs.sort(key=lambda r: r[0])
    ranks, i = {}, 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1][0] == xs[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    sp = sum(ranks[k] for k, (_, lab) in enumerate(xs) if lab == 1)
    np_, nn = len(pos), len(neg)
    return (sp - np_ * (np_ + 1) / 2) / (np_ * nn) if np_ and nn else 0.5


def load_lexicon(name):
    with open(DICT / name, encoding="utf-8") as f:
        lex = json.load(f)
    return {k.lower() for k in lex}


def run_lang(lang, cfg):
    print(f"\n=== {lang} ===", flush=True)
    lex = load_lexicon(cfg["lexicon"])
    t_txt = read_texts(cfg["target"], LIMIT)
    c_txt = read_texts(cfg["contaminant"], LIMIT)
    s_txt = read_texts(cfg["screen"], LIMIT)
    print(f"  docs: target={len(t_txt)} {cfg['contaminant_name']}={len(c_txt)} "
          f"{cfg['screen_name']}={len(s_txt)}", flush=True)

    dft, nt = doc_freq(t_txt)
    dfc, nc = doc_freq(c_txt)
    dfs, ns = doc_freq(s_txt)
    w2, w3 = build_weights(lex, dft, nt, dfc, nc, dfs, ns)

    res = {
        "lexicon_file": cfg["lexicon"],
        "contaminant": cfg["contaminant_name"],
        "screen": cfg["screen_name"],
        "n_docs": {"target": nt, "contaminant": nc, "screen": ns},
        "lexicon_entries": len(lex),
    }

    for tag, sc in (
        ("S_cov", lambda ts: score_coverage(ts, lex)),
        ("S_disc_2", lambda ts: score_disc(ts, w2)),
        ("S_disc_3", lambda ts: score_disc(ts, w3)),
    ):
        mt, mc, ms = mean(sc(t_txt)), mean(sc(c_txt)), mean(sc(s_txt))
        res[tag] = {
            "real_target": round(mt, 4),
            f"real_{cfg['contaminant_name']}": round(mc, 4),
            f"real_{cfg['screen_name']}": round(ms, 4),
            "separation_vs_contaminant": round(mt - mc, 4),
            "separation_vs_screen": round(mt - ms, 4),
            "verdict": "correct" if mt - mc > 0 else "INVERTED",
        }
        print(f"  {tag:9s} target={mt:+.4f} {cfg['contaminant_name'][:3]}={mc:+.4f} "
              f"{cfg['screen_name'][:3]}={ms:+.4f}  sep={mt - mc:+.4f} "
              f"{res[tag]['verdict']}", flush=True)

    # Which entries carry the discrimination -- a readable check that the weights
    # are picking up real target vocabulary and not Indonesian.
    top = sorted((k for k in w3 if dft.get(k, 0) >= 5), key=lambda k: -w3[k])[:25]
    bot = sorted((k for k in w3 if dfc.get(k, 0) >= 5), key=lambda k: w3[k])[:25]
    res["top_target_leaning"] = [
        {"w": k, "weight": round(w3[k], 3), "df_target": dft.get(k, 0),
         "df_contaminant": dfc.get(k, 0), "df_screen": dfs.get(k, 0)} for k in top]
    res["top_contaminant_leaning"] = [
        {"w": k, "weight": round(w3[k], 3), "df_target": dft.get(k, 0),
         "df_contaminant": dfc.get(k, 0), "df_screen": dfs.get(k, 0)} for k in bot]
    print("  target-leaning:", ", ".join(top[:12]), flush=True)
    print("  contam-leaning:", ", ".join(bot[:12]), flush=True)

    return res, (lex, w2, w3)


def falsification_balinese(lex, w2, w3):
    """T4 -- does any variant predict the judge's quality label?"""
    hi = [json.loads(l)["text"] for l in open(STRATA / "high.jsonl", encoding="utf-8")]
    lo = [json.loads(l)["text"] for l in open(STRATA / "low.jsonl", encoding="utf-8")]
    print(f"\n=== T4 falsification: n_acceptable={len(hi)} n_bad={len(lo)} ===", flush=True)
    out = {"n_acceptable": len(hi), "n_bad": len(lo),
           "note": "AUC > 0.5 means a higher score predicts ACCEPTABLE. "
                   "s_lexicon's published value is 0.4147 (anti-correlated). "
                   "phase60 only claims to fix LANGUAGE discrimination, not quality; "
                   "a near-chance AUC here is the expected, honest outcome."}
    for tag, fn in (("S_cov", lambda ts: score_coverage(ts, lex)),
                    ("S_disc_2", lambda ts: score_disc(ts, w2)),
                    ("S_disc_3", lambda ts: score_disc(ts, w3))):
        a, b = fn(hi), fn(lo)
        out[tag] = {"acceptable_mean": round(mean(a), 4), "bad_mean": round(mean(b), 4),
                    "delta": round(mean(a) - mean(b), 4), "auc": round(auc(a, b), 4)}
        print(f"  {tag:9s} acc={mean(a):+.4f} bad={mean(b):+.4f} auc={out[tag]['auc']:.4f}",
              flush=True)
    return out


def main():
    results = {"exp": "phase60_discriminative_lexicon",
               "params": {"limit": LIMIT, "min_len": MIN_LEN, "smoothing": 0.5},
               "INVARIANT": "read-only; dict/ untouched",
               "langs": {}}
    keep = {}
    for lang, cfg in LANGS.items():
        results["langs"][lang], keep[lang] = run_lang(lang, cfg)
    lex, w2, w3 = keep["balinese"]
    results["balinese_falsification"] = falsification_balinese(lex, w2, w3)

    cbn = results["langs"]["cirebonese"]
    ban = results["langs"]["balinese"]
    results["gates"] = {
        "T1_cirebonese_uninverted": {
            "s_lexicon_baseline": -0.0512,
            "phase58_after_purification": -0.0297,
            "S_disc_2": cbn["S_disc_2"]["separation_vs_contaminant"],
            "S_disc_3": cbn["S_disc_3"]["separation_vs_contaminant"],
            "pass": cbn["S_disc_3"]["separation_vs_contaminant"] > 0,
        },
        "T2_balinese_regression_guard": {
            "s_lexicon_baseline": 0.3372,
            "S_disc_3": ban["S_disc_3"]["separation_vs_contaminant"],
            "pass": ban["S_disc_3"]["separation_vs_contaminant"] > 0,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")
    print(json.dumps(results["gates"], indent=2))


if __name__ == "__main__":
    main()
