#!/usr/bin/env python
"""S2.26 -- is the corpus the target language, or its dominant neighbour?

The vocabulary screen (S2.18) and the marker screen (S2.25) both answer "is this some OTHER
language". Neither can answer "is this Indonesian rather than Minangkabau", because a Malayic
variety shares most of its vocabulary with the standard: membership in a target vocabulary is
satisfied by Indonesian text. Rebuilding min's vocabulary with the dictionary's 6,665 identity
pairs excluded changes nothing (dictionary headword types 14,365 -> 9,032, but the vocabulary
only 110,039 -> 109,706 and the flagged share not at all), because the vocabulary comes from
144K human parallel targets, not the dictionary. The signal is in the RATES, not the
membership -- the same finding as phase59 for Cirebonese vs Javanese.

So: log-odds markers between the target and its neighbour, restricted to the most frequent
tokens (a closed-class proxy) so the test measures grammar rather than topic. A passage scores

    score = (#target_markers - #neighbour_markers) / (#target_markers + #neighbour_markers)

in [-1, +1]. The threshold is not chosen by hand: it is the one that flags at most MAX_FPR of
held-out GOLD target text, and the neighbour-side detection rate at that threshold is reported
so a weak test cannot be mistaken for a clean corpus.

Indonesian reference text is the source side of the language's own human parallel pairs
(perfectly domain-matched to the target side) plus an independent Indonesian corpus.

    python -m scaleres.dataprep.screen_neighbour report --langs min ace bug
    python -m scaleres.dataprep.screen_neighbour drop            # ace v5 -> v6 (D14)
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict

from scaleres.dataprep.qc_parallel import PAR, ROOT, toks

RESULTS = ROOT / "autoresearch/experiments/results"

TOP_TOKENS = 1200      # closed-class proxy: markers are drawn from the most frequent tokens
MIN_LOGODDS = 0.30     # |log10 rate ratio| for a token to become a marker
MIN_MARKERS = 4        # a passage needs this many matched markers to be scored at all
MAX_FPR = 0.02         # threshold is set so at most this share of gold target text is flagged
HOLDOUT = 0.3
SEED = 0

NEIGHBOUR = {"min": "indonesian", "ace": "indonesian", "bug": "indonesian", "mak": "indonesian"}
ID_CORPUS = "dataset/cpt/id_valid_hq_5000"
CORPORA = {
    "min": ["dataset/cpt/min_real_v5_train"],
    "ace": ["dataset/cpt/ace_real_v5_train", "dataset/cpt/ace_real_v6_train"],
    "bug": ["dataset/cpt/bug_real_v5_train"],
    "mak": ["dataset/clean/mak/mono.jsonl"],
}
# Languages whose neighbour-like passages are REMOVED, not just measured (D14). bug is left
# alone on purpose: its Indonesian is code-mixing inside its largest source, not stray text.
DROP = {"ace": ("v5", "v6")}
GOLD = {"min": "dataset/eval/min/ood_clean", "ace": "dataset/eval/ace/ood_clean",
        "bug": "dataset/eval/bug/ood_clean", "mak": None}


def parallel_sides(lang: str) -> tuple[list, list]:
    """(target-side human text, Indonesian source-side text) -- domain-matched by construction."""
    from datasets import load_from_disk
    p = PAR / f"{lang}_v1"
    if not p.exists():
        return [], []
    df = load_from_disk(str(p)).select_columns(["tier", "src_lang", "src_text", "tgt_text"]).to_pandas()
    h = df[df.tier == "human"]
    return (h.tgt_text.dropna().tolist(),
            h[h.src_lang == "ind"].src_text.dropna().tolist())


def read_texts(path: str, limit: int | None = None) -> list:
    from datasets import load_from_disk
    p = ROOT / path
    if p.suffix == ".jsonl":
        out = [json.loads(l)["text"] for l in open(p, encoding="utf-8")]
    else:
        d = load_from_disk(str(p))
        col = "text" if "text" in d.column_names else d.column_names[0]
        out = list(d[col])
    return out[:limit] if limit else out


def doc_freq(texts: list) -> tuple[Counter, int]:
    c = Counter()
    for t in texts:
        c.update(set(toks(t)))
    return c, len(texts)


def fit_markers(tgt: list, nbr: list) -> tuple[set, set, dict]:
    """Log-odds markers, drawn only from the most frequent tokens of the two sides combined."""
    tc, tn = doc_freq(tgt)
    nc, nn = doc_freq(nbr)
    common = Counter()
    for w, c in tc.items():
        common[w] += c / max(tn, 1)
    for w, c in nc.items():
        common[w] += c / max(nn, 1)
    pool = [w for w, _ in common.most_common(TOP_TOKENS)]
    tm, nm, lo = set(), set(), {}
    for w in pool:
        rt = (tc.get(w, 0) + 0.5) / (tn + 1)
        rn = (nc.get(w, 0) + 0.5) / (nn + 1)
        v = math.log10(rt / rn)
        lo[w] = round(v, 3)
        if v >= MIN_LOGODDS:
            tm.add(w)
        elif v <= -MIN_LOGODDS:
            nm.add(w)
    return tm, nm, lo


def score(text: str, tm: set, nm: set) -> float | None:
    tt = toks(text)
    a = sum(w in tm for w in tt)
    b = sum(w in nm for w in tt)
    if a + b < MIN_MARKERS:
        return None
    return (a - b) / (a + b)


EVAL_CONTAMINATED = -0.9   # a "gold" item this neighbour-like is not target-language at all


def pick_threshold(gold_scores: list) -> tuple[float, int]:
    """Lowest score we will still call target-language: the MAX_FPR quantile of gold text.

    Gold items scoring at or below EVAL_CONTAMINATED are excluded first and counted. They are
    not target-language: FLORES+ min carries a handful of untranslated Indonesian sentences
    ("Pola pemikiran konvergen adalah teknik pemecahan masalah..."), and with them in the
    quantile the threshold collapsed to -1.0 and the screen detected 0% of known Indonesian.
    The count is reported, because it is a defect in the eval floor as much as in the corpus."""
    bad = [x for x in gold_scores if x <= EVAL_CONTAMINATED]
    s = sorted(x for x in gold_scores if x > EVAL_CONTAMINATED)
    if not s:
        return 0.0, len(bad)
    return round(s[max(0, int(MAX_FPR * len(s)) - 1)], 4), len(bad)


def fit(lang: str, id_corpus: list | None = None) -> dict | None:
    """Markers and threshold for one language. The RNG is seeded per language, so the screen
    that removes text (`drop`) is the same one `report` measured, whatever else ran first."""
    rng = random.Random(f"{SEED}-{lang}")
    if id_corpus is None:
        id_corpus = read_texts(ID_CORPUS, 6000)
    tgt, src_ind = parallel_sides(lang)
    if not tgt:
        return None
    rng.shuffle(tgt)
    cut = int(len(tgt) * HOLDOUT)
    held_t, fit_t = tgt[:cut], tgt[cut:]
    nbr_all = src_ind + id_corpus
    rng.shuffle(nbr_all)
    ncut = int(len(nbr_all) * HOLDOUT)
    held_n, fit_n = nbr_all[:ncut], nbr_all[ncut:]
    tm, nm, lo = fit_markers(fit_t, fit_n)

    gold_path = GOLD.get(lang)
    gold = read_texts(gold_path) if gold_path and (ROOT / gold_path).exists() else held_t
    gold_src = gold_path if gold_path and (ROOT / gold_path).exists() else "held-out human parallel targets"
    gs = [x for x in (score(t, tm, nm) for t in gold) if x is not None]
    thr, eval_bad = pick_threshold(gs)
    hn = [x for x in (score(t, tm, nm) for t in held_n) if x is not None]
    ht = [x for x in (score(t, tm, nm) for t in held_t) if x is not None]
    detect = sum(x < thr for x in hn) / max(len(hn), 1)
    return dict(tm=tm, nm=nm, lo=lo, thr=thr, eval_bad=eval_bad, gs=gs, hn=hn, ht=ht,
                detect=detect, gold_src=gold_src)


def run(langs: list[str]) -> None:
    out = {}
    id_corpus = read_texts(ID_CORPUS, 6000)
    for lang in langs:
        f = fit(lang, id_corpus)
        if f is None:
            print(f"{lang}: no human parallel text, skipped")
            continue
        tm, nm, lo, thr, eval_bad = f["tm"], f["nm"], f["lo"], f["thr"], f["eval_bad"]
        gs, hn, ht, detect, gold_src = f["gs"], f["hn"], f["ht"], f["detect"], f["gold_src"]

        rep = {"lang": lang, "neighbour": NEIGHBOUR[lang],
               "markers": {"target": len(tm), "neighbour": len(nm), "pool": TOP_TOKENS,
                           "min_logodds": MIN_LOGODDS},
               "threshold": thr, "max_fpr": MAX_FPR,
               "validation": {"gold_source": gold_src, "gold_n": len(gs),
                              "gold_items_excluded_as_eval_contamination": eval_bad,
                              "gold_eval_contamination_share": round(eval_bad / max(len(gs), 1), 4),
                              "gold_median": round(sorted(gs)[len(gs)//2], 3) if gs else None,
                              "gold_flagged": round(sum(x < thr for x in gs)/max(len(gs),1), 4),
                              "heldout_target_n": len(ht),
                              "heldout_target_median": round(sorted(ht)[len(ht)//2], 3) if ht else None,
                              "neighbour_n": len(hn),
                              "neighbour_median": round(sorted(hn)[len(hn)//2], 3) if hn else None,
                              "neighbour_detection_rate": round(detect, 4)},
               "top_target_markers": sorted(tm, key=lambda w: -lo[w])[:20],
               "top_neighbour_markers": sorted(nm, key=lambda w: lo[w])[:20],
               "corpora": {}}
        print(f"\n===== {lang} vs {NEIGHBOUR[lang]}")
        print(f"  markers: {len(tm)} target / {len(nm)} neighbour, from the top {TOP_TOKENS} tokens")
        print(f"  target markers:    {' '.join(rep['top_target_markers'][:14])}")
        print(f"  neighbour markers: {' '.join(rep['top_neighbour_markers'][:14])}")
        print(f"  threshold {thr} (set at {MAX_FPR:.0%} FPR on gold: {gold_src}, n={len(gs)}; "
              f"{eval_bad} gold items excluded as untranslated {NEIGHBOUR[lang]})")
        print(f"  gold median {rep['validation']['gold_median']}, "
              f"neighbour median {rep['validation']['neighbour_median']}, "
              f"neighbour detection {detect:.1%}")
        if detect < 0.5:
            print(f"  WARNING: the test detects only {detect:.1%} of known Indonesian -- "
                  f"corpus numbers below are a LOWER BOUND, not a measurement")

        for path in CORPORA[lang]:
            if not (ROOT / path).exists():
                print(f"  {path}: MISSING")
                continue
            tot = flagged = unscored = 0
            bysrc = defaultdict(lambda: [0, 0])
            ex = []
            from datasets import load_from_disk
            p = ROOT / path
            if p.suffix == ".jsonl":
                rows = ((json.loads(l)["text"], "mono") for l in open(p, encoding="utf-8"))
            else:
                d = load_from_disk(str(p))
                srcs = d["source"] if "source" in d.column_names else ["?"] * len(d)
                rows = zip(d["text"], srcs)
            for t, s in rows:
                tot += len(t)
                bysrc[s][0] += len(t)
                sc = score(t, tm, nm)
                if sc is None:
                    unscored += len(t)
                    continue
                if sc < thr:
                    flagged += len(t)
                    bysrc[s][1] += len(t)
                    if len(ex) < 4:
                        ex.append({"score": round(sc, 3), "source": s, "text": t[:150]})
            rep["corpora"][path] = {
                "chars": tot, "neighbour_like_chars": flagged,
                "neighbour_like_char_share": round(flagged / max(tot, 1), 4),
                "unscorable_char_share": round(unscored / max(tot, 1), 4),
                "by_source": {k: round(v[1] / v[0], 4) for k, v in
                              sorted(bysrc.items(), key=lambda kv: -kv[1][1]) if v[0]},
                "examples": ex}
            print(f"  {path}: {tot/1e6:.1f}M chars -> {NEIGHBOUR[lang]}-like "
                  f"{flagged/max(tot,1):.2%} (unscorable {unscored/max(tot,1):.1%})")
            for k, v in list(rep["corpora"][path]["by_source"].items())[:6]:
                print(f"      {k:<34}{v:>7.2%}")
            for e in ex[:2]:
                print(f"      [{e['score']} {e['source']}] {e['text'][:110]!r}")
        out[lang] = rep
    path = RESULTS / "S2_26_neighbour_screen.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    prev.update(out)
    path.write_text(json.dumps(prev, indent=1, ensure_ascii=False))
    print(f"\nwrote {path}")


def drop(lang: str) -> None:
    """Write {lang}_real_{new}_{split} = {old} minus passages scoring below the threshold.

    Passages with too few markers to score are KEPT: unscorable is not evidence of Indonesian.
    The old version is never modified."""
    from datasets import load_from_disk
    old, new = DROP[lang]
    f = fit(lang)
    thr = f["thr"]
    print(f"{lang}: threshold {thr}, neighbour detection {f['detect']:.1%}, "
          f"{len(f['tm'])}/{len(f['nm'])} markers")
    rep = {"exp": f"S2.26_drop_{new}", "lang": lang, "from": old, "to": new, "threshold": thr,
           "neighbour_detection_rate": round(f["detect"], 4),
           "gold_flagged": round(sum(x < thr for x in f["gs"]) / max(len(f["gs"]), 1), 4),
           "splits": {}}
    for split in ("train", "val"):
        src = ROOT / "dataset/cpt" / f"{lang}_real_{old}_{split}"
        dst = ROOT / "dataset/cpt" / f"{lang}_real_{new}_{split}"
        d = load_from_disk(str(src))
        sc = [score(t, f["tm"], f["nm"]) for t in d["text"]]
        keep = [i for i, x in enumerate(sc) if x is None or x >= thr]
        n_in = sum(len(t) for t in d["text"])
        kept = d.select(keep)
        n_out = sum(len(t) for t in kept["text"])
        kept.save_to_disk(str(dst))
        bysrc = defaultdict(lambda: [0, 0])
        for t, s, x in zip(d["text"], d["source"], sc):
            bysrc[s][0] += len(t)
            if x is not None and x < thr:
                bysrc[s][1] += len(t)
        rep["splits"][split] = {
            "docs_in": len(d), "docs_out": len(kept), "chars_in": n_in, "chars_out": n_out,
            "dropped_char_share": round(1 - n_out / max(n_in, 1), 4),
            "dropped_by_source": {k: round(v[1] / v[0], 4) for k, v in
                                  sorted(bysrc.items(), key=lambda kv: -kv[1][1]) if v[1]}}
        print(f"  {split}: {len(d):,} -> {len(kept):,} docs, {n_in/1e6:.1f}M -> {n_out/1e6:.1f}M chars "
              f"(dropped {1 - n_out / max(n_in, 1):.2%}) -> {dst.name}")
    path = RESULTS / f"S2_26_drop_{lang}_{new}.json"
    path.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["report", "drop"])
    ap.add_argument("--langs", nargs="+", default=None)
    a = ap.parse_args()
    if a.stage == "drop":
        for lang in a.langs or list(DROP):
            drop(lang)
    else:
        run(a.langs or list(NEIGHBOUR))


if __name__ == "__main__":
    main()
