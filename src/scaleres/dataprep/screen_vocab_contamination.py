#!/usr/bin/env python
"""S2.22 -- is a corpus actually in the language it claims?

Found in S2.18: 20% of the ace corpus chars were romanised Korean lyrics, English keyword
spam and OCR-mangled German that the GlotLID document screen accepted as Acehnese (both ace
and romanised Korean are full of `geu`/`eu`). ban, mak and cbn came through the same screen
and were never checked, so this runs the same target-vocabulary test on them.

A paragraph is "off-language" when fewer than MIN_VOCAB of its tokens are target-language
vocabulary: dictionary headwords plus tokens seen at least twice in TRUSTED text (hand-made
or human-translated sources of that language, never eval sets). Vocabularies differ in size
per language, so a held-out fifth of the trusted text is scored too: its flagged share is the
screen's own false-positive floor, and the corpus numbers mean nothing without it.

    python -m scaleres.dataprep.screen_vocab_contamination --langs ace min bug mak ban cbn
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from scaleres.dataprep.qc_parallel import DICT, PAR, ROOT, toks

RESULTS = ROOT / "autoresearch/experiments/results"
MIN_VOCAB = 0.25
MIN_TOKENS = 8            # shorter paragraphs carry too little evidence either way
HOLDOUT = 0.2

# Trusted text per language: (kind, path, field). Never an eval set -- no FLORES/SIB/NusaX/
# Belebele/MMLU -- and never the corpus being screened.
TRUSTED = {
    "ace": [("parallel_human", "ace_v1", "tgt_text")],
    "min": [("parallel_human", "min_v1", "tgt_text")],
    "bug": [("parallel_human", "bug_v1", "tgt_text")],
    "mak": [("parallel_human", "mak_v1", "tgt_text")],
    "ban": [("hf", "dataset/raw/ban/bali_wiki", None), ("hf", "dataset/raw/ban/bali_udhr", None),
            ("hf", "dataset/raw/ban/bali_indonmt", None)],
    "cbn": [("csv", "dataset/annotation/cbn_sample_300/cbn.csv", "cirebonese")],
}
# Corpora to screen, newest real corpus of each language
TARGETS = {
    "ace": ["dataset/cpt/ace_real_v4_train", "dataset/cpt/ace_real_v3_train"],
    "min": ["dataset/cpt/min_real_v4_train"],
    "bug": ["dataset/cpt/bug_real_v4_train"],
    "mak": ["dataset/clean/mak/mono.jsonl"],
    "ban": ["dataset/cpt/ban_clean_v6_train", "dataset/cpt/ban_hq_200k"],
    "cbn": ["dataset/cpt/cbn_clean_v3_train", "dataset/cpt/cbn_expanded_v4_train"],
}


def texts(kind: str, path: str, field: str | None) -> list[str]:
    from datasets import load_from_disk
    if kind == "parallel_human":
        d = load_from_disk(str(PAR / path))
        df = d.select_columns(["tier", field]).to_pandas()
        return df[df.tier == "human"][field].tolist()
    if kind == "csv":
        import pandas as pd
        return pd.read_csv(ROOT / path)[field].dropna().tolist()
    p = ROOT / path
    if p.suffix == ".jsonl":
        return [json.loads(l)["text"] for l in open(p, encoding="utf-8")]
    d = load_from_disk(str(p))
    col = field or ("text" if "text" in d.column_names else d.column_names[0])
    return d[col]


def vocabulary(lang: str, trusted: list[str]) -> tuple[set, dict]:
    """Dictionary headwords + tokens seen twice in the trusted text."""
    heads = Counter()
    dict_path = DICT / lang / "combined_v1.jsonl"
    if dict_path.exists():
        for l in open(dict_path, encoding="utf-8"):
            heads.update(toks(json.loads(l)["headword"]))
    seen = Counter(t for x in trusted for t in set(toks(x)))
    vocab = set(heads) | {w for w, c in seen.items() if c >= 2}
    return vocab, {"dict_headwords": len(heads), "trusted_docs": len(trusted),
                   "trusted_types": len(seen), "vocab_size": len(vocab)}


def score(texts_iter, vocab: set) -> tuple[list, int, int]:
    """Per paragraph: (chars, vocab_rate, text). Returns rows plus skipped chars/paragraphs."""
    rows, short_chars, short_n = [], 0, 0
    for t in texts_iter:
        for para in re.split(r"\n{2,}", t):
            tt = toks(para)
            if len(tt) < MIN_TOKENS:
                short_chars += len(para); short_n += 1
                continue
            rows.append((len(para), sum(w in vocab for w in tt) / len(tt), para))
    return rows, short_chars, short_n


def summarize(rows: list) -> dict:
    tot = sum(r[0] for r in rows) or 1
    off = [r for r in rows if r[1] < MIN_VOCAB]
    med = sorted(r[1] for r in rows)[len(rows) // 2] if rows else None
    return {"paragraphs": len(rows), "chars": tot, "median_vocab_rate": round(med, 3) if med else None,
            "off_language_paragraphs": len(off), "off_language_char_share": round(sum(r[0] for r in off) / tot, 4)}


def run(langs: list[str]) -> None:
    rng = random.Random(0)
    out = {}
    for lang in langs:
        trusted = [x for kind, path, field in TRUSTED[lang] for x in texts(kind, path, field)]
        rng.shuffle(trusted)
        cut = int(len(trusted) * HOLDOUT)
        held, fit = trusted[:cut], trusted[cut:]
        vocab, info = vocabulary(lang, fit)
        held_rows, _, _ = score(held, vocab)
        rep = {"lang": lang, "min_vocab_rate": MIN_VOCAB, "vocabulary": info,
               "holdout_trusted": summarize(held_rows), "targets": {}}
        print(f"\n== {lang}  vocab {info['vocab_size']:,} from {info['trusted_docs']:,} trusted texts"
              f"  | held-out trusted flagged {rep['holdout_trusted']['off_language_char_share']:.1%}"
              f" (median rate {rep['holdout_trusted']['median_vocab_rate']})")
        for path in TARGETS[lang]:
            if not (ROOT / path).exists():
                print(f"   {path}: MISSING"); continue
            rows, sc, sn = score(texts("hf", path, None), vocab)
            s = summarize(rows)
            s["short_paragraphs_skipped"] = sn
            s["short_chars_skipped"] = sc
            rep["targets"][path] = s
            print(f"   {path}: {s['chars']/1e6:.1f}MB  median {s['median_vocab_rate']}  "
                  f"off-language {s['off_language_char_share']:.1%} of chars")
            off = [r for r in rows if r[1] < MIN_VOCAB]
            if off:
                s["samples"] = [{"vocab_rate": round(r[1], 2), "text": r[2][:200]}
                                for r in rng.sample(off, min(5, len(off)))]
                for x in s["samples"][:3]:
                    print(f"      [{x['vocab_rate']}] {x['text'][:130]!r}")
        out[lang] = rep
    path = RESULTS / "S2_22_vocab_contamination.json"
    prev = json.loads(path.read_text()) if path.exists() else {}   # keep languages screened earlier
    prev.update(out)
    path.write_text(json.dumps(prev, indent=1, default=str))
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=list(TARGETS))
    run(ap.parse_args().langs)


if __name__ == "__main__":
    main()
