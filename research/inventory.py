#!/usr/bin/env python
"""Token inventory: how much data exists per language, real vs synthetic.

    python research/inventory.py            # all languages
    python research/inventory.py --langs ban cbn

METHOD, because the number is only as good as its unit (F8). Exhaustively
tokenizing 116 GB is not worth the hours, so each dataset is measured by
two-level sampling and the result is an ESTIMATE, marked as such:

    1. sample up to N documents, stride-selected across the whole dataset
    2. mean chars/doc x row count            -> total characters
    3. tokenize the sample                   -> chars per token
    4. total characters / chars-per-token    -> tokens

One REFERENCE tokenizer is used for every language so the columns are
comparable. That is deliberately not the tokenizer any given model will train
with: per-language tokenizers do not exist for min/ace/bug/mak yet, and a
Balinese-fitted tokenizer flatters Balinese. Treat these as a common yardstick
for planning, never as a training budget -- for that, tokenize with the actual
tokenizer of the run.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF_TOKENIZER = ROOT / "models/G0-ban-midtrain-strong"   # 32k, the ban track's
SAMPLE_DOCS = 120

# (glob, language-or-None, tier). tier is the split the user asked for:
#   real-hq   -- screened/cleaned real text, what you would actually pretrain on
#   real-raw  -- pulled but not yet screened; an upper bound, not a corpus
#   synthetic -- model-generated
#   task      -- instruction/QA/eval-shaped, not free prose
#   parallel  -- sentence-aligned pairs
SOURCES = [
    ("dataset/clean/*/mono.jsonl",            None, "real-hq"),
    ("dataset/cpt/ban_clean_v6_train",        "ban", "real-hq"),
    ("dataset/cpt/cbn_clean_v3_train",        "cbn", "real-hq"),
    ("dataset/cpt/cbn_expanded_v4_train",     "cbn", "real-hq"),
    ("dataset/cpt/jav_clean_v3",              "jav", "real-hq"),
    ("dataset/cpt/sun_wiki_raw",              "sun", "real-hq"),
    ("dataset/cpt/id_valid_hq_5000",          "ind", "real-hq"),
    ("dataset/raw/*/mono/*.jsonl",            None, "real-raw"),
    ("dataset/raw/ban/all_bali_hq_clean",     "ban", "real-raw"),
    ("dataset/raw/cbn/all_cbn_hq_clean",      "cbn", "real-raw"),
    ("dataset/arms/a/*/pilot/*",              None, "synthetic"),
    ("dataset/arms/b/*/pilot/*",              None, "synthetic"),
    # the generated pools live one level deeper than the pilots
    ("dataset/arms/a/*/dedup/*.jsonl",        None, "synthetic"),
    ("dataset/arms/b/*/dedup/*.jsonl",        None, "synthetic"),
    # scaling_subsets/{10M,30M,100M,300M} are NESTED subsets of one pool --
    # verified: 30M/100M/300M share their first document. Summing them
    # triple-counts, so only the largest is taken.
    ("dataset/arms/c/scaling_subsets/300M",   "ban", "synthetic"),
    ("dataset/raw/nusa_github/paragraph/*.jsonl", None, "real-hq"),
    ("dataset/raw/nusa_github/parallel/*.jsonl",  None, "parallel"),
    ("dataset/raw/nusa_github/lexicon/*.jsonl",   None, "lexicon"),
    ("dataset/raw/*/task/*.jsonl",            None, "task"),
    ("dataset/midtraining/id_midtrain_balanced", "ind", "task"),
    ("dataset/eval/*/ood_clean",              None, "eval"),
    ("dataset/parallel/2lang/*",              None, "parallel"),
    ("dataset/parallel/3lang/*",              None, "parallel"),
]

LANG_TOKENS = [("cbn_jav", "cbn"), ("jv_cbn", "cbn"), ("su_cbn", "cbn"),
               ("id_cbn", "cbn"), ("cirebon", "cbn"), ("/cbn", "cbn"),
               ("balinese", "ban"), ("bali", "ban"), ("/ban", "ban"),
               ("/min", "min"), ("/ace", "ace"), ("/bug", "bug"), ("/mak", "mak"),
               ("javanese", "jav"), ("/jav", "jav"), ("sun_", "sun"),
               ("/ind", "ind"), ("id_", "ind")]

TEXTY = ("text", "content", "output", "balinese", "cirebonese", "target")


def guess_lang(path: str, default=None):
    low = "/" + path.lower()
    for tok, lang in LANG_TOKENS:
        if tok in low:
            return lang
    return default


def iter_texts(path: Path, limit: int):
    """Yield up to `limit` stride-sampled texts, plus the total row count."""
    if path.suffix == ".jsonl":
        n = sum(1 for _ in open(path, "rb"))
        step = max(1, n // limit)
        out = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i % step == 0 and len(out) < limit:
                    try:
                        out.append(json.loads(line).get("text") or "")
                    except json.JSONDecodeError:
                        pass
        return out, n
    from datasets import load_from_disk
    try:
        d = load_from_disk(str(path))
    except Exception:
        return [], 0
    if hasattr(d, "keys") and not hasattr(d, "num_rows"):
        d = d[list(d.keys())[0]]
    col = next((c for c in TEXTY if c in d.column_names), None)
    if col is None:
        return [], len(d)
    n = len(d)
    step = max(1, n // limit)
    idx = list(range(0, n, step))[:limit]
    return [d[i][col] or "" for i in idx], n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=None)
    ap.add_argument("--sample", type=int, default=SAMPLE_DOCS)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(str(REF_TOKENIZER))

    rows = []
    seen = set()
    for pattern, fixed_lang, tier in SOURCES:
        for p in sorted(ROOT.glob(pattern)):
            if p in seen or not (p.is_dir() or p.suffix == ".jsonl"):
                continue
            if p.is_dir() and not (p / "state.json").exists():
                continue
            seen.add(p)
            rel = str(p.relative_to(ROOT))
            lang = fixed_lang or guess_lang(rel)
            if a.langs and lang not in a.langs:
                continue
            texts, n_rows = iter_texts(p, a.sample)
            texts = [t for t in texts if isinstance(t, str) and t]
            if not texts or not n_rows:
                continue
            chars = sum(len(t) for t in texts)
            ntok = sum(len(tk(t, add_special_tokens=False)["input_ids"]) for t in texts)
            cpt = chars / max(1, ntok)
            total_chars = int(chars / len(texts) * n_rows)
            rows.append({"path": rel, "lang": lang or "?", "tier": tier,
                         "rows": n_rows, "chars": total_chars,
                         "chars_per_token": round(cpt, 2),
                         "tokens": int(total_chars / cpt)})

    agg = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for r in rows:
        cell = agg[r["lang"]][r["tier"]]
        cell[0] += r["rows"]; cell[1] += r["chars"]; cell[2] += r["tokens"]

    tiers = ["real-hq", "real-raw", "synthetic", "task", "parallel", "lexicon", "eval"]
    print(f"\nTOKEN INVENTORY  (reference tokenizer: {REF_TOKENIZER.name}, "
          f"32k vocab; estimates from {a.sample}-doc samples)\n")
    head = f"{'lang':5s} " + " ".join(f"{t:>12s}" for t in tiers)
    print(head); print("-" * len(head))
    order = ["ban", "cbn", "min", "ace", "bug", "mak", "jav", "sun", "ind", "?"]
    for lang in [l for l in order if l in agg] + [l for l in agg if l not in order]:
        cells = []
        for t in tiers:
            tok = agg[lang][t][2]
            cells.append(f"{tok/1e6:11.2f}M" if tok else f"{'-':>12s}")
        print(f"{lang:5s} " + " ".join(cells))

    print("\nTOTALS")
    for t in tiers:
        tot = sum(agg[l][t][2] for l in agg)
        if tot:
            print(f"  {t:10s} {tot/1e6:10.2f}M tokens")

    print("\nPER-DATASET DETAIL (top by tokens)")
    for r in sorted(rows, key=lambda x: -x["tokens"])[:28]:
        print(f"  {r['lang']:4s} {r['tier']:9s} {r['path'][:52]:52s} "
              f"{r['rows']:>9,} rows {r['tokens']/1e6:8.2f}M tok "
              f"({r['chars_per_token']} ch/tok)")

    out = ROOT / "research/inventory.json"
    out.write_text(json.dumps({
        "reference_tokenizer": str(REF_TOKENIZER.relative_to(ROOT)),
        "sample_docs": a.sample,
        "note": ("Estimates. mean chars/doc x rows -> chars; chars / "
                 "chars-per-token -> tokens. One reference tokenizer for "
                 "cross-language comparability; NOT a training budget."),
        "by_language": {l: {t: {"rows": v[0], "chars": v[1], "tokens": v[2]}
                            for t, v in d.items()} for l, d in agg.items()},
        "datasets": rows,
    }, indent=1), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
