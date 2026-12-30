#!/usr/bin/env python
"""Phase 58: make each target lexicon actually about its own language.

THE DEFECT, MEASURED. phase55 audited every entry of both dictionaries and found the
Cirebonese lexicon carries the Javanese closed-class core as "Cirebonese" -- ing, saka,
kanthi, sampeyan, amarga, menyang, saiki, babagan, banjur, marang, kowe. Twenty-eight
entries, but they are the highest-frequency function words in the contaminant, and the
consequence is a SIGN:

    s_lexicon on real Cirebonese  0.4015
    s_lexicon on real Javanese    0.4527   <- the gate prefers the contaminant

A gate in that state does not merely fail to help. Raising its threshold makes the
corpus MORE Javanese. Every Cirebonese filtering decision in the programme was taken
with it, including the sun_Latn admission that took the keep rate from 67% to 93.2%.

THE REMOVAL RULE, AND WHY IT IS CONSERVATIVE. An entry is removed only when all three
hold against at least one neighbour language:

    1. it appears in at most --max-target-df documents of the REAL target corpus
    2. it is positively attested in that neighbour (rate >= --min-df)
    3. it is at least --ratio times more frequent there than in the target

Condition 1 is the safeguard that matters. A smoothed ratio alone would delete words
that are genuinely Balinese but happen to be rare in a Wikisource-heavy corpus; requiring
near-absence from the target corpus as well means we only remove words for which we have
BOTH positive evidence of the neighbour AND negative evidence of the target.

WHAT IS DELIBERATELY NOT REMOVED:
  * shared vocabulary. Cirebonese IS a Javanese variety and Balinese borrows heavily
    from Indonesian and Sanskrit. A word in both corpora is not contamination, and
    removing it would be a claim about language boundaries this project cannot make.
  * unattested entries -- absent from every corpus here. For Cirebonese that is 10,068
    of 15,622, because the real corpus is 1,246 documents. "Missing from a tiny corpus"
    is not evidence of "not a word", and deleting them would gut the dictionary.

NEIGHBOURS SCREENED: Javanese, Sundanese and Indonesian for both languages. Sundanese
matters specifically because Cirebon sits on the Javanese-Sundanese border, the corpus
filter admits sun_Latn, and there is a separate variety called Cirebon Sundanese that
the pipeline may be conflating with bahasa Cirebon.

NOTHING IS OVERWRITTEN. dict/ is copied to dict_purified/ and only the copy is edited.
Both directions are rewritten consistently: a word removed from the target lexicon is
also removed from every gloss list in the Indonesian->target direction, and an entry
whose gloss list empties is dropped. Otherwise lexicon_hints() would keep serving words
that s_lexicon no longer recognises.

VALIDATION IS BUILT IN. The script recomputes s_lexicon separation on real target vs
each neighbour, before and after. If purification does not un-invert Cirebonese, it says
so rather than declaring success.

Writes: dict_purified/                                  (drop-in replacement directory)
        experiments/results/phase58_purify_lexicons.json
        experiments/results/phase58_removed_entries.json (full audit trail)
"""
import argparse
import collections
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
SRC_DICT = ROOT / "dict"
OUT_DICT = ROOT / "dict_purified"
RESULTS = ROOT / "autoresearch/experiments/results/phase58_purify_lexicons.json"
AUDIT = ROOT / "autoresearch/experiments/results/phase58_removed_entries.json"

WORD = re.compile(r"[a-zàéèêëìíîïòóôõöùúûüñçăěĕîôû']+", re.I)

NEIGHBOURS = {
    "javanese":   ROOT / "dataset/cpt/jav_clean_v3",
    "sundanese":  ROOT / "dataset/cpt/sun_wiki_raw",
    "indonesian": ROOT / "dataset/cpt/id_valid_hq_5000",
}

LANGS = {
    "balinese": {
        "target_lex": "bali_idn.json",     # target word -> [indonesian glosses]
        "idn_lex": "idn_bali.json",        # indonesian -> [target words]
        "corpora": [ROOT / "dataset/cpt/ban_clean_v6_train"],
    },
    "cirebonese": {
        "target_lex": "cbn_idn.json",
        "idn_lex": "idn_cbn.json",
        "corpora": [ROOT / "dataset/cpt/cbn_clean_v3_train",
                    ROOT / "dataset/eval/cbn_ood_clean"],
    },
}


def tokens(t):
    return WORD.findall((t or "").lower())


def doc_freq(paths, limit):
    from datasets import load_from_disk
    df = collections.Counter()
    n = 0
    for p in ([paths] if isinstance(paths, Path) else paths):
        d = load_from_disk(str(p))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        col = next((c for c in ("text", "cirebonese", "balinese", "javanese", "content")
                    if c in d.column_names), d.column_names[0])
        k = min(limit, len(d))
        for t in d.select(range(k))[col]:
            n += 1
            for w in set(tokens(t)):
                df[w] += 1
    return df, n


def s_lexicon(texts, lex):
    """lexicon_utils.s_lexicon_score, reimplemented so it can take an arbitrary lexicon."""
    out = []
    for t in texts:
        toks = [x for x in set(tokens(t)) if len(x) >= 3]
        out.append(sum(1 for x in toks if x in lex) / len(toks) if toks else 0.0)
    return round(sum(out) / len(out), 4) if out else None


def sample_texts(paths, limit):
    from datasets import load_from_disk
    texts = []
    for p in ([paths] if isinstance(paths, Path) else paths):
        d = load_from_disk(str(p))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        col = next((c for c in ("text", "cirebonese", "balinese", "javanese", "content")
                    if c in d.column_names), d.column_names[0])
        texts += list(d.select(range(min(limit, len(d))))[col])
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40000, help="max docs read per corpus")
    ap.add_argument("--ratio", type=float, default=8.0)
    ap.add_argument("--min-df", type=float, default=0.002)
    ap.add_argument("--max-target-df", type=int, default=2,
                    help="remove only words appearing in at most this many target docs")
    a = ap.parse_args()

    # ---- copy first, edit only the copy ----
    if OUT_DICT.exists():
        shutil.rmtree(OUT_DICT)
    shutil.copytree(SRC_DICT, OUT_DICT)
    print(f"copied {SRC_DICT} -> {OUT_DICT} ({len(list(OUT_DICT.iterdir()))} files); "
          f"source untouched", flush=True)

    print("\nreading neighbour corpora", flush=True)
    ndf = {}
    for name, p in NEIGHBOURS.items():
        if not p.exists():
            print(f"  !! {name}: {p} missing -- SKIPPED, screen is incomplete", flush=True)
            continue
        ndf[name] = doc_freq([p], a.limit)
        print(f"  {name}: {ndf[name][1]:,} docs, {len(ndf[name][0]):,} types", flush=True)

    res = {"exp": "phase58_purify_lexicons",
           "params": {"limit": a.limit, "ratio": a.ratio, "min_df": a.min_df,
                      "max_target_df": a.max_target_df},
           "neighbours_screened": sorted(ndf),
           "INVARIANT": "dict/ is untouched; all edits are in dict_purified/",
           "langs": {}}
    audit = {}

    for lang, cfg in LANGS.items():
        print(f"\n=== {lang} ===", flush=True)
        lex = json.loads((SRC_DICT / cfg["target_lex"]).read_text())
        idn = json.loads((SRC_DICT / cfg["idn_lex"]).read_text())
        tdf, tn = doc_freq(cfg["corpora"], a.limit)
        print(f"  lexicon {cfg['target_lex']}: {len(lex):,} entries; "
              f"real corpus {tn:,} docs", flush=True)

        remove, why = {}, collections.Counter()
        for w in lex:
            if len(w) < 3:
                continue
            dt = tdf.get(w, 0)
            if dt > a.max_target_df:
                continue                       # well attested in the target: keep
            rt = (dt + 0.5) / (tn + 1)
            for name, (df, n) in ndf.items():
                rc = (df.get(w, 0) + 0.5) / (n + 1)
                if rc >= a.min_df and rc / rt >= a.ratio:
                    remove[w] = {"blamed_on": name, "df_target": dt,
                                 "df_neighbour": df.get(w, 0),
                                 "gloss": (lex.get(w) or [None])[0]}
                    why[name] += 1
                    break
        print(f"  removing {len(remove):,} of {len(lex):,} "
              f"({len(remove) / len(lex):.2%}) -- " +
              ", ".join(f"{k}={v}" for k, v in why.most_common()), flush=True)
        top = sorted(remove.items(), key=lambda kv: -kv[1]["df_neighbour"])[:25]
        print("  worst offenders: " + ", ".join(w for w, _ in top), flush=True)

        # ---- rewrite both directions ----
        new_lex = {k: v for k, v in lex.items() if k not in remove}
        new_idn, emptied = {}, 0
        for k, glosses in idn.items():
            kept = [g for g in glosses if g not in remove]
            if kept:
                new_idn[k] = kept
            else:
                emptied += 1
        (OUT_DICT / cfg["target_lex"]).write_text(
            json.dumps(new_lex, ensure_ascii=False))
        (OUT_DICT / cfg["idn_lex"]).write_text(
            json.dumps(new_idn, ensure_ascii=False))
        print(f"  {cfg['idn_lex']}: {len(idn):,} -> {len(new_idn):,} entries "
              f"({emptied:,} lost every gloss)", flush=True)

        # ---- validation: does the gate point the right way now? ----
        tt = sample_texts(cfg["corpora"], 2000)
        sep = {"before": {}, "after": {}}
        sep["before"]["target"] = s_lexicon(tt, lex)
        sep["after"]["target"] = s_lexicon(tt, new_lex)
        for name, p in NEIGHBOURS.items():
            if name not in ndf:
                continue
            nt = sample_texts([p], 2000)
            sep["before"][name] = s_lexicon(nt, lex)
            sep["after"][name] = s_lexicon(nt, new_lex)
        verdict = {}
        for name in ndf:
            b = sep["before"]["target"] - sep["before"][name]
            aft = sep["after"]["target"] - sep["after"][name]
            verdict[name] = {
                "margin_before": round(b, 4), "margin_after": round(aft, 4),
                "status": ("fixed: was inverted, now correct" if b < 0 <= aft else
                           "still inverted" if aft < 0 else
                           "was already correct" if b >= 0 else "unclear"),
            }
            print(f"  vs {name:11s} margin {b:+.4f} -> {aft:+.4f}  "
                  f"{verdict[name]['status']}", flush=True)

        res["langs"][lang] = {
            "target_lex": cfg["target_lex"], "idn_lex": cfg["idn_lex"],
            "entries_before": len(lex), "entries_after": len(new_lex),
            "removed": len(remove),
            "removed_rate": round(len(remove) / len(lex), 4),
            "removed_by_neighbour": dict(why),
            "idn_entries_before": len(idn), "idn_entries_after": len(new_idn),
            "idn_entries_emptied": emptied,
            "s_lexicon": sep, "verdict": verdict,
            "worst_offenders": [{"word": w, **d} for w, d in top],
        }
        audit[lang] = remove

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"\npurified dictionaries -> {OUT_DICT}")
    print(f"full removal audit    -> {AUDIT.name}")
    print("\nPHASE58 COMPLETE")


if __name__ == "__main__":
    main()
