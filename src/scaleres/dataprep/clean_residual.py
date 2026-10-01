#!/usr/bin/env python
"""S2.28 -- remove the residual junk that training the S2.27 tokenizers exposed.

Byte-level BPE spends merges on whatever repeats, so the longest entries of a freshly trained
vocabulary are a cheap audit of what the earlier screens missed: 64x repeated CJK characters
and insect family names in min, homoglyph Russian and French/German/Dutch keyword spam in ace
and bug. Five screens, applied in order, each accounted separately:

  script     letters in a foreign script (Cyrillic, Greek, CJK, kana, Hangul, Thai, Indic,
             Hebrew, ...) are >= SCRIPT_ALONE of all letters, or >= SCRIPT_SHARE with none of
             the target's own markers. Arabic script is never foreign here (Jawi / Jawoe);
             Lontara is native to bug. Presence is not evidence: bug's nusa-translation is full
             of genuine one-sentence articles quoting a Russian or Chinese name in its own
             script ("Valeri Nikolayevich Kubasov (bahasa Rusia: ...)"), where the name alone
             is >5% of the letters. Cyrillic e-grave / io (U+0400/0401/0450/0451) are not
             foreign: genuine Acehnese gold text types them for e-grave / e-diaeresis.
  homoglyph  3+ words mixing Cyrillic and Latin letters ("OчeHb coдepжaTeлbHo", and Indonesian ads
             written "bеnаr mudаh" to dodge spam filters). Genuine quoting never mixes alphabets
             inside a word; this caught the spam that SCRIPT_ALONE lets through when a passage
             happens to contain a target word ("Nyan Nyan" -- nyan is Acehnese).
  runs       a letter repeated 20+ times ("hhhhhhhh", "nyaaaaaan") is COLLAPSED to three, not
             dropped -- the passage around it is often genuine (the largest ace hit was an
             80K-char Acehnese forum dump).
  european   English/French/German/Dutch. Membership-striking (S2.25) empties these lists for
             min and bug, whose parallel sets quote English and French titles, so markers are
             struck by FREQUENCY in the target's human text instead. And a rate threshold alone
             cannot work: in ace even low-density hits are keyword spam ("meuble tv bo concept"),
             in bug they are genuine Buginese naming a film. What separates them is the target's
             own markers -- spam has none -- so a passage is flagged only when it has at least
             EU_RATE foreign markers AND more foreign markers than target markers (S2.26's
             target-vs-Indonesian markers, which are distinctively target words).
  stubs      min Wikipedia bot templates (species, asteroids) recirculated through web crawls,
             often glued into collages. Sentence-level: a passage is dropped when template
             sentences are >= STUB_SHARE of its chars. Genuine animal articles that mention
             "famili Anatidae" once score 0.1-0.2 and stay.
  neighbour  Indonesian, for the languages in NEIGHBOUR_DROP (D14): the S2.26 screen.

Every screen is measured on the gold eval floor first and reported with its false-positive rate.
Inputs are never modified; each language gets a new version.

    python -m scaleres.dataprep.clean_residual
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

from scaleres.dataprep.qc_parallel import DICT, PAR, ROOT, toks
from scaleres.dataprep import screen_offlanguage as so
from scaleres.dataprep import screen_neighbour as sn

RESULTS = ROOT / "autoresearch/experiments/results"
CPT = ROOT / "dataset/cpt"

VERSIONS = {"min": ("v5", "v6"), "ace": ("v6", "v7"), "bug": ("v5", "v6")}
NEIGHBOUR_DROP = {"min"}      # ace was already done in v6; bug keeps its code-mixing (D14)

SCRIPT_SHARE = 0.05
SCRIPT_ALONE = 0.3
FOREIGN_SCRIPT = re.compile(
    r"[\u0370-\u03FF\u0402-\u044F\u0452-\u052F\u0530-\u058F\u0590-\u05FF\u0900-\u0DFF"
    r"\u0E00-\u0EFF\u10A0-\u10FF\u1100-\u11FF\u2E80-\u2FDF\u3040-\u30FF\u3100-\u31FF"
    r"\u3400-\u4DBF\u4E00-\u9FFF\uA960-\uA97F\uAC00-\uD7AF\uF900-\uFAFF\uFF66-\uFF9F]")
MIXED = re.compile(r"\b(?=\w*[\u0402-\u044F\u0452-\u052F])(?=\w*[A-Za-z])\w+\b")
MIXED_WORDS = 3
RUN = re.compile(r"([^\W\d_])\1{19,}")

EU = ["english", "french", "german", "dutch", "commerce"]
EU_MIN_TOKENS = 5          # keyword-spam lines are often 5-8 tokens long
EU_MIN_HITS = 2            # one foreign word is a name ("Grand Prix Hungaria"), not a language
EU_RATE = 0.02
STRIKE_DOC_RATE = 1e-3        # a marker used in >= 0.1% of the target's human texts is the target's

STUB_SHARE = 0.3
SENT = re.compile(r"(?<=[.!?])\s+|\n+|(?<=[a-z])(?=\d{4} [A-Z]{2}\d)")
STUB = re.compile("|".join([
    r"\badolah\b[^.]{0,80}\b(lalek|langau|lawah|kumbang|ngengat|kupu-kupu|sarangga|rangik|spesies|genus)\b"
    r"[^.]{0,80}\b(famili|suku|subfamili|ordo|kelas)\b",
    r"\bspesies (ko|iko) juo marupokan bagian dari\b",
    r"\bnamo ilmiah (dari )?spesies (ko|iko)\b",
    r"\b(famili|subfamili|genus|ordo|filum|kelas|suku)\s+[A-Z][a-z]+(idae|inae|ini|ptera|oidea|ales|aceae|ae)\b",
    r"\badolah sabuah asteroid\b", r"\basteroid ko\b", r"\bmagnitudo mutlak",
    r"\bditamukan pado tanggal\b.*\bdek\b",
]))


def script_share(t: str) -> float:
    letters = sum(c.isalpha() for c in t)
    return len(FOREIGN_SCRIPT.findall(t)) / max(letters, 1)


def stub_share(t: str) -> float:
    return sum(len(s) for s in SENT.split(t) if STUB.search(s)) / max(len(t), 1)


def eu_markers(lang: str) -> tuple[set, dict]:
    """English/French/German/Dutch markers, minus words the target itself uses."""
    from datasets import load_from_disk
    df = load_from_disk(str(PAR / f"{lang}_v1")).select_columns(["tier", "tgt_text"]).to_pandas()
    human = df[df.tier == "human"].tgt_text.dropna().tolist()
    dfreq = Counter()
    for t in human:
        dfreq.update(set(toks(t)))
    heads = set()
    p = DICT / lang / "combined_v1.jsonl"
    if p.exists():
        for l in open(p, encoding="utf-8"):
            heads.update(toks(json.loads(l)["headword"]))
    keep, struck = set(), {}
    for c in EU:
        cand = {t for m in so.MARKERS[c].split() for t in toks(m)}
        used = lambda w: dfreq.get(w, 0) / max(len(human), 1) >= STRIKE_DOC_RATE
        # commerce is struck by usage only: `meuble` is an ace headword but genuine text never uses it
        s = sorted(w for w in cand if used(w) or (c != "commerce" and w in heads))
        struck[c] = s
        keep |= cand - set(s)
    return keep, struck


class Screens:
    def __init__(self, lang: str):
        self.lang = lang
        self.eu, self.eu_struck = eu_markers(lang)
        nf = sn.fit(lang)
        self.tm = nf["tm"] - self.eu
        self.nb = nf if lang in NEIGHBOUR_DROP else None

    def european(self, t: str) -> bool:
        tt = toks(t)
        if len(tt) < EU_MIN_TOKENS:
            return False
        e = sum(w in self.eu for w in tt)
        return e >= EU_MIN_HITS and e / len(tt) >= EU_RATE and e > sum(w in self.tm for w in tt)

    def reason(self, t: str) -> str | None:
        ss = script_share(t)
        if ss >= SCRIPT_ALONE or (ss >= SCRIPT_SHARE and not any(w in self.tm for w in toks(t))):
            return "script"
        if len(MIXED.findall(t)) >= MIXED_WORDS:
            return "homoglyph"
        if self.european(t):
            return "european"
        if stub_share(t) >= STUB_SHARE:
            return "stubs"
        if self.nb is not None:
            s = sn.score(t, self.nb["tm"], self.nb["nm"])
            if s is not None and s < self.nb["thr"]:
                return "neighbour"
        return None


def clean(lang: str) -> dict:
    from datasets import load_from_disk
    old, new = VERSIONS[lang]
    sc = Screens(lang)
    gold = so.gold_texts(lang)
    gold_hits = Counter(r for r in (sc.reason(t) for t in gold) if r)
    rep = {"exp": "S2.28_clean_residual", "lang": lang, "from": old, "to": new,
           "params": {"script_share": SCRIPT_SHARE, "script_alone": SCRIPT_ALONE, "mixed_words": MIXED_WORDS, "run_len": 20, "eu_rate": EU_RATE, "eu_min_tokens": EU_MIN_TOKENS, "eu_min_hits": EU_MIN_HITS,
                      "strike_doc_rate": STRIKE_DOC_RATE, "stub_share": STUB_SHARE,
                      "neighbour": lang in NEIGHBOUR_DROP},
           "eu_markers": len(sc.eu), "eu_struck": sc.eu_struck, "target_markers": len(sc.tm),
           "gold": {"n": len(gold), "flagged_by": dict(gold_hits),
                    "fpr": round(sum(gold_hits.values()) / max(len(gold), 1), 5)},
           "splits": {}}
    if sc.nb is not None:
        rep["neighbour"] = {"threshold": sc.nb["thr"], "detection": round(sc.nb["detect"], 4)}
    print(f"== {lang} {old} -> {new}: gold n={len(gold)} flagged {dict(gold_hits)}", flush=True)
    for split in ("train", "val"):
        d = load_from_disk(str(CPT / f"{lang}_real_{old}_{split}"))
        reasons = [sc.reason(t) for t in d["text"]]
        keep = [i for i, r in enumerate(reasons) if r is None]
        n_in = sum(len(t) for t in d["text"])
        by = Counter()
        bysrc = defaultdict(Counter)
        ex = defaultdict(list)
        for t, s, r in zip(d["text"], d["source"], reasons):
            if r:
                by[r] += len(t)
                bysrc[r][s] += len(t)
                if len(ex[r]) < 3:
                    ex[r].append(t[:140])
        kept = d.select(keep)
        n_runs = sum(1 for t in kept["text"] if RUN.search(t))
        kept = kept.map(lambda r: {"text": RUN.sub(lambda m: m.group(1) * 3, r["text"])})
        kept.save_to_disk(str(CPT / f"{lang}_real_{new}_{split}"))
        n_out = sum(len(t) for t in kept["text"])
        rep["splits"][split] = {
            "docs_in": len(d), "docs_out": len(kept), "chars_in": n_in, "chars_out": n_out,
            "dropped_char_share": round(1 - n_out / max(n_in, 1), 4),
            "by_screen": {k: round(v / n_in, 5) for k, v in by.most_common()},
            "runs_collapsed_docs": n_runs,
            "top_sources": {k: dict(v.most_common(3)) for k, v in bysrc.items()},
            "examples": dict(ex)}
        print(f"   {split}: {len(d):,} -> {len(kept):,} docs, {n_in/1e6:.1f}M -> {n_out/1e6:.1f}M chars "
              f"(-{1 - n_out / max(n_in, 1):.2%}) " +
              " ".join(f"{k} {v / n_in:.2%}" for k, v in by.most_common()), flush=True)
    (RESULTS / f"S2_28_clean_residual_{lang}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=list(VERSIONS))
    for lang in ap.parse_args().langs:
        clean(lang)


if __name__ == "__main__":
    main()
