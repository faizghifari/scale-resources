#!/usr/bin/env python
"""S2.24 -- put the min/ace/bug/mak lexicons into the shapes the generation pipeline reads.

The pipeline wants three files per language, and so far only Balinese and Cirebonese have
them:

    dict/<lang>_idn.json        target -> [Indonesian glosses]   (prompt hints, s_lexicon)
    dict/idn_<lang>.json        Indonesian -> [target]           (prompt hints)
    dict/<language>_weights.json  discriminativeness weight per lexicon entry

The weights exist because membership scoring is broken for close language pairs: it ranked
real Javanese ABOVE real Cirebonese, since a variety shares its neighbour's function words
and the signal is in the RATES, not in the membership (phase59). Same method here:

    w(x) = clip(log10(doc_rate_target / max over neighbours of doc_rate_neighbour), +-1)

Neighbours are Indonesian plus the other target languages, which matters for bug/mak (both
South Sulawesi) and for min (a Malayic variety whose neighbour is the Indonesian standard).
Weights are fit on half the target text and validated on the held-out half against each
neighbour, so an inverted gate shows up here rather than downstream.

    python -m scaleres.dataprep.build_generation_dicts --langs min ace bug mak
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
from pathlib import Path

from scaleres.dataprep.qc_parallel import DICT, PAR, RESULTS, ROOT

OUT = ROOT / "dict"
WORD = re.compile(r"[a-zàéèêëìíîïòóôõöùúûüñçăěĕîôû']+", re.I)
MIN_LEN = 3
CLIP = 1.0
LIMIT = 8000              # docs read per corpus, as phase59 used
SEED = 11
LANGUAGE = {"min": "minangkabau", "ace": "acehnese", "bug": "buginese", "mak": "makassarese"}
# Target text per language: the capped real corpus, plus human parallel targets for the
# languages whose corpus is small. Never an eval set.
CORPORA = {
    "min": ["dataset/cpt/min_real_v4_train"],
    "ace": ["dataset/cpt/ace_real_v4_train"],
    "bug": ["dataset/cpt/bug_real_v4_train"],
    "mak": ["dataset/cpt/mak_real_v4_train"],
}
NEIGHBOUR_CORPORA = {"indonesian": "dataset/cpt/id_valid_hq_5000"}


# The bug and mak lexicons are kaikki-derived and partly written in a linguist's notation
# that never appears in running text: schwa, glottal stops, single-letter velar/palatal
# nasals and length marks, plus whole entries in Lontara script. 12% of bug headwords and
# 24% of mak carry such characters, and another 11% / 25% are non-Latin. Unfolded, a
# corpus word never matches its own dictionary entry, which is what made the mined-pair
# check read 0.23 precise while the mined pairs were in fact right.
IPA_FOLD = {0x259: "e", 0x25B: "e", 0x254: "o", 0x14B: "ng", 0x272: "ny",
            0x2BC: "'", 0x294: "'", 0x2D0: "", 0x3A: ""}
NON_LATIN = re.compile(r"[^\x00-\x7F\u00C0-\u024F]")


def fold_ortho(w: str) -> str:
    return re.sub(r"[-]", "", w.translate(IPA_FOLD).lower()).strip()


def tokens(t: str) -> list:
    return WORD.findall((t or "").lower())


def doc_freq(texts: list) -> tuple[collections.Counter, int]:
    c = collections.Counter()
    for t in texts:
        c.update(set(tokens(t)))
    return c, len(texts)


def read_texts(path: str, limit: int = LIMIT) -> list:
    from datasets import load_from_disk
    d = load_from_disk(str(ROOT / path))
    if hasattr(d, "keys") and not hasattr(d, "column_names"):
        d = d[list(d.keys())[0]]
    col = next((c for c in ("text", "content") if c in d.column_names), d.column_names[0])
    return list(d.select(range(min(limit, len(d))))[col])


def human_targets(lang: str, limit: int = LIMIT) -> list:
    from datasets import load_from_disk
    p = PAR / f"{lang}_v1"
    if not p.exists():
        return []
    df = load_from_disk(str(p)).select_columns(["tier", "tgt_text"]).to_pandas()
    return df[df.tier == "human"].tgt_text.tolist()[:limit]


def lexicons(lang: str) -> tuple[dict, dict]:
    """target -> [ind glosses] and ind -> [target], lowercased, deduplicated, sorted."""
    t2i, i2t = collections.defaultdict(list), collections.defaultdict(list)
    with open(DICT / lang / "combined_v1.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if r.get("translation_lang") != "ind":
                continue
            head = fold_ortho(r["headword"])
            if not head or NON_LATIN.search(head):
                continue                      # Lontara-script entries cannot match Latin text
            for piece in re.split(r"[,;/]", r["translation"]):
                gloss = piece.strip().lower()
                if not head or not gloss or len(gloss.split()) > 3:
                    continue
                if gloss not in t2i[head]:
                    t2i[head].append(gloss)
                if head not in i2t[gloss]:
                    i2t[gloss].append(head)
    return {k: sorted(v) for k, v in t2i.items()}, {k: sorted(v) for k, v in i2t.items()}


def fit_weights(lex: dict, tdf, tn, ndfs: dict) -> dict:
    w = {}
    for k in lex:
        if len(k) < MIN_LEN:
            continue
        rt = (tdf.get(k, 0) + 0.5) / (tn + 1)
        rn = max((d.get(k, 0) + 0.5) / (n + 1) for d, n in ndfs.values())
        w[k] = max(-CLIP, min(CLIP, math.log10(rt / rn)))
    return w


def score(texts: list, lex: dict, weights: dict | None) -> float:
    vals = []
    for t in texts:
        k = [x for x in set(tokens(t)) if len(x) >= MIN_LEN]
        if not k:
            continue
        if weights is None:
            vals.append(sum(1 for x in k if x in lex) / len(k))
        else:
            vals.append(sum(weights.get(x, 0.0) for x in k if x in lex) / len(k))
    return round(sum(vals) / len(vals), 4) if vals else None


def build(langs: list[str]) -> None:
    OUT.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    corpora = {l: (read_texts(CORPORA[l][0]) + human_targets(l)) for l in set(langs) | set(LANGUAGE)}
    neighbours = {k: read_texts(v) for k, v in NEIGHBOUR_CORPORA.items()}
    rep = {}
    for lang in langs:
        t2i, i2t = lexicons(lang)
        (OUT / f"{lang}_idn.json").write_text(json.dumps(t2i, ensure_ascii=False, indent=0))
        (OUT / f"idn_{lang}.json").write_text(json.dumps(i2t, ensure_ascii=False, indent=0))

        texts = list(corpora[lang])
        rng.shuffle(texts)
        half = len(texts) // 2
        fit, held = texts[:half], texts[half:]
        nb = {k: doc_freq(v) for k, v in neighbours.items()}
        for other in LANGUAGE:
            if other != lang and corpora.get(other):
                nb[other] = doc_freq(corpora[other][:LIMIT])
        tdf, tn = doc_freq(fit)
        w = fit_weights(t2i, tdf, tn, nb)
        (OUT / f"{LANGUAGE[lang]}_weights.json").write_text(json.dumps(w, ensure_ascii=False))

        # held-out validation: target text must outscore every neighbour, weighted
        margins = {}
        target_m = score(held, t2i, w)
        target_unw = score(held, t2i, None)
        for name, texts_n in list(neighbours.items()) + [
                (o, corpora[o][:LIMIT]) for o in LANGUAGE if o != lang and corpora.get(o)]:
            margins[name] = {"weighted": round(target_m - (score(texts_n, t2i, w) or 0), 4),
                             "membership": round(target_unw - (score(texts_n, t2i, None) or 0), 4)}
        rep[lang] = {"entries_target_to_ind": len(t2i), "entries_ind_to_target": len(i2t),
                     "weights": len(w), "target_docs": len(texts),
                     "held_out_target_score": {"weighted": target_m, "membership": target_unw},
                     "margin_vs_neighbour": margins,
                     "inverted_against": [k for k, v in margins.items() if v["weighted"] <= 0]}
        print(f"{lang}: {len(t2i):,} target->ind, {len(i2t):,} ind->target, {len(w):,} weights; "
              f"margins " + ", ".join(f"{k} {v['weighted']:+.3f}" for k, v in margins.items()))
    path = RESULTS / "S2_24_generation_dicts.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    prev.update(rep)
    path.write_text(json.dumps(prev, indent=1, ensure_ascii=False))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["min", "ace", "bug", "mak"])
    ap.add_argument("--mine", action="store_true", help="mine extra ind->target pairs from parallel text")
    a = ap.parse_args()
    if a.mine:
        mine(a.langs)
    else:
        build(a.langs)




# --- mining extra Indonesian->target entries from the human parallel pairs ----------------
# bug and mak dictionaries are mostly English-glossed (bug 2,165 Indonesian entries of 7,747,
# mak 766 of 9,257), which leaves the ind->target hint block nearly empty for exactly the two
# languages whose corpora are weakest. Their parallel sets are large and human (bug 130K, mak
# 9.9K ind->target pairs), so word pairs are mined from them by Dice coefficient and checked
# against the curated dictionary on languages that HAVE one (min, ace).
MINE_MIN_COUNT = 4
MINE_MIN_DICE = 0.35


def mine_pairs(lang: str) -> dict:
    from datasets import load_from_disk
    df = load_from_disk(str(PAR / f"{lang}_v1")).select_columns(
        ["tier", "src_lang", "src_text", "tgt_text"]).to_pandas()
    df = df[(df.tier == "human") & (df.src_lang == "ind")]
    cs, ct, cst = collections.Counter(), collections.Counter(), collections.Counter()
    for s, t in zip(df.src_text, df.tgt_text):
        ss = {w for w in tokens(s) if len(w) >= MIN_LEN}
        tt = {w for w in tokens(t) if len(w) >= MIN_LEN}
        cs.update(ss)
        ct.update(tt)
        cst.update((a, b) for a in ss for b in tt)
    best = {}
    for (a, b), n in cst.items():
        if n < MINE_MIN_COUNT:
            continue
        dice = 2 * n / (cs[a] + ct[b])
        if dice >= MINE_MIN_DICE and dice > best.get(a, (0, None))[0]:
            best[a] = (dice, b)
    return {a: [b] for a, (d, b) in best.items()}


def mine(langs: list[str]) -> None:
    rep = {}
    for lang in langs:
        mined = mine_pairs(lang)
        _, i2t = lexicons(lang)
        overlap = [a for a in mined if a in i2t]
        agree = [a for a in overlap if mined[a][0] in i2t[a]]
        new = {a: v for a, v in mined.items() if a not in i2t}
        (OUT / f"idn_{lang}_mined.json").write_text(json.dumps(mined, ensure_ascii=False, indent=0))
        rep[lang] = {"mined": len(mined), "already_in_dictionary": len(overlap),
                     "agree_with_dictionary": len(agree),
                     "precision_vs_dictionary": round(len(agree) / max(len(overlap), 1), 3),
                     "new_entries": len(new),
                     "dictionary_ind_entries": len(i2t),
                     "params": {"min_count": MINE_MIN_COUNT, "min_dice": MINE_MIN_DICE}}
        print(f"{lang}: mined {len(mined):,}, {len(new):,} new; checked against the dictionary on "
              f"{len(overlap):,} shared keys -> precision {rep[lang]['precision_vs_dictionary']}")
    path = RESULTS / "S2_24_generation_dicts_mined.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    prev.update(rep)
    path.write_text(json.dumps(prev, indent=1, ensure_ascii=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
