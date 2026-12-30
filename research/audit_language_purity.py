#!/usr/bin/env python
"""Score every Balinese/Cirebonese-bearing column in the repo for LANGUAGE purity.

Motivated by F52/F53: the Cirebonese OOD eval set turned out to be mostly
Indonesian, and the Cirebonese parallel corpus turned out to be Javanese krama.
Both had been in use for months. Neither was caught because nothing had ever
scored these corpora against a real-corpus anchor.

WHAT THIS IS AND IS NOT. s_disc measures LANGUAGE, not quality -- its AUC
against judge-labelled quality strata is 0.5015, i.e. chance (F51 found it does
not predict downstream training value either). It was validated for exactly one
job, telling target text from a confusable neighbour, at 94-98% recall on gold
data. That is the job here. Do not read a purity number as a quality number.

THRESHOLD. Rather than pick a cut by hand, each language's threshold is the
midpoint between its real-corpus anchor and its strongest SCREENED rival
anchor. Unscreened anchors are excluded: the Cirebonese scorer does not screen
Balinese, so Balinese text scores +0.79 on it and would flatter any corpus that
happened to contain some.

    python research/audit_language_purity.py            # everything
    python research/audit_language_purity.py --lang cirebonese
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "autoresearch/exp"))
OUT = ROOT / "research" / "language_purity.json"

# Anchors the scorer does NOT screen for, and so cannot separate from target.
UNSCREENED = {"cirebonese": {"real_balinese"}, "balinese": set()}

# (path, lang, column). column=None means "text".
TARGETS = [
    # --- evaluation: the rulers. Wrong here poisons every comparison. ---
    ("dataset/eval/ban/nusax_ood",                  "balinese",   None),
    ("dataset/eval/ban/nusax_ood_clean",            "balinese",   None),
    ("dataset/eval/ban/nusax_test_clean",           "balinese",   None),
    ("dataset/eval/cbn/ood_clean",                  "cirebonese", None),
    # --- real CPT corpora ---
    ("dataset/cpt/ban_clean_v6_train",              "balinese",   None),
    ("dataset/cpt/cbn_clean_v3_train",              "cirebonese", None),
    ("dataset/cpt/cbn_clean_v3_val",                "cirebonese", None),
    ("dataset/cpt/cbn_expanded_v4_train",           "cirebonese", None),
    ("dataset/cpt/cbn_expanded_v4_val",             "cirebonese", None),
    ("dataset/cpt/cbn_hq_2k",                       "cirebonese", None),
    ("dataset/cpt/cbn_valid_hq_1000",               "cirebonese", None),
    ("dataset/cpt/cbn_valid_hq_500",                "cirebonese", None),
    ("dataset/raw/cbn/all_cbn_hq_clean",            "cirebonese", None),
    ("dataset/raw/cbn/all_cbn_hq_dedup",            "cirebonese", None),
    # --- parallel: the target side is what gets shown to the generator ---
    ("dataset/parallel/2lang/id_cbn_127k_filtered", "cirebonese", "translated_text"),
    ("dataset/parallel/2lang/jv_cbn_24k",           "cirebonese", "translated_text"),
    ("dataset/parallel/2lang/su_cbn_28k",           "cirebonese", "translated_text"),
    ("dataset/parallel/3lang/balinese_annotation-filter_bt-valid-pct_85",   "balinese",   "balinese"),
    ("dataset/parallel/3lang/balinese_annotation-filter_valid-pct_50",      "balinese",   "balinese"),
    ("dataset/parallel/3lang/cirebonese_annotation-filter_bt-valid-pct_80", "cirebonese", "cirebonese"),
    ("dataset/parallel/3lang/cirebonese_annotation-filter_valid-pct_50",    "cirebonese", "cirebonese"),
    ("dataset/parallel/3lang/combined_705k_dedup_clean_filtered-id", "balinese",   "balinese"),
    ("dataset/parallel/3lang/combined_705k_dedup_clean_filtered-id", "cirebonese", "cirebonese"),
    ("dataset/parallel/3lang/filtered_1k_short_nowiki",             "balinese",   "balinese"),
    ("dataset/parallel/3lang/filtered_1k_short_nowiki",             "cirebonese", "cirebonese"),
    # --- previously generated synthetic (the shipped pipeline) ---
    ("dataset/parallel/synthetic/raw",              "balinese",   "balinese"),
    ("dataset/parallel/synthetic/raw",              "cirebonese", "cirebonese"),
    ("dataset/parallel/synthetic/filtered_heuristic", "balinese",   "balinese"),
    ("dataset/parallel/synthetic/filtered_heuristic", "cirebonese", "cirebonese"),
    ("dataset/parallel/synthetic_clean/clean_v1",   "balinese",   "balinese"),
    ("dataset/parallel/synthetic_clean/clean_v1",   "cirebonese", "cirebonese"),
    # --- current-generation synthetic ---
    ("dataset/cpt/ban_synth_ctrl",                  "balinese",   None),
    ("dataset/cpt/ban_synth_real2",                 "balinese",   None),
]


def load_any(path):
    """HF dataset dir, DatasetDict, or a directory of .jsonl."""
    from datasets import load_from_disk
    p = Path(path)
    if (p / "dataset_dict.json").exists():
        d = load_from_disk(str(p))
        return d[list(d.keys())[0]]
    if (p / "dataset_info.json").exists() or (p / "state.json").exists():
        return load_from_disk(str(p))
    files = sorted(p.glob("*.jsonl"))
    if files:
        return {"_jsonl": files}
    raise FileNotFoundError(path)


def sample_texts(ds, col, n, rng):
    if isinstance(ds, dict) and "_jsonl" in ds:
        texts = []
        for f in ds["_jsonl"]:
            for line in open(f, encoding="utf-8"):
                try:
                    texts.append(json.loads(line).get(col or "text") or "")
                except json.JSONDecodeError:
                    continue
                if len(texts) >= n * 4:
                    break
            if len(texts) >= n * 4:
                break
        rng.shuffle(texts)
        return [t for t in texts if len(t) > 60][:n]
    col = col or "text"
    if col not in ds.column_names:
        raise KeyError(f"{col} not in {ds.column_names}")
    idx = rng.sample(range(len(ds)), min(n * 3, len(ds)))
    return [t for t in ds.select(idx)[col] if t and len(t) > 60][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["balinese", "cirebonese"])
    ap.add_argument("--n", type=int, default=500, help="docs sampled per column")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from s_disc import s_disc_score, ANCHORS, SCORER_VERSION

    thr = {}
    for lang, anc in ANCHORS.items():
        rivals = {k: v for k, v in anc.items()
                  if k != "real_target" and k not in UNSCREENED.get(lang, set())}
        strongest = max(rivals, key=rivals.get)
        thr[lang] = {"value": (anc["real_target"] + rivals[strongest]) / 2,
                     "anchor": anc["real_target"],
                     "rival": strongest, "rival_value": rivals[strongest]}

    print(f"scorer: {SCORER_VERSION}")
    for lang, t in thr.items():
        print(f"  {lang:11s} anchor {t['anchor']:+.3f} | strongest screened rival "
              f"{t['rival']} {t['rival_value']:+.3f} | threshold {t['value']:+.3f}")
    print()
    hdr = f"{'dataset':58s} {'col':16s} {'n':>5} {'median':>8} {'pure%':>7}  verdict"
    print(hdr); print("-" * len(hdr))

    rng = random.Random(a.seed)
    rows = []
    for path, lang, col in TARGETS:
        if a.lang and lang != a.lang:
            continue
        if not os.path.exists(path):
            print(f"{path:58s} {'-':16s} MISSING")
            continue
        try:
            ds = load_any(path)
            texts = sample_texts(ds, col, a.n, rng)
        except Exception as e:
            print(f"{path:58s} {str(col):16s} ERR {type(e).__name__}: {str(e)[:40]}")
            continue
        if not texts:
            print(f"{path:58s} {str(col):16s} EMPTY")
            continue
        sc = sorted(s_disc_score(t, lang) for t in texts)
        med = sc[len(sc) // 2]
        pure = 100.0 * sum(1 for s in sc if s >= thr[lang]["value"]) / len(sc)
        verdict = ("clean" if pure >= 75 else
                   "MIXED" if pure >= 45 else
                   "CONTAMINATED")
        rows.append({"path": path, "lang": lang, "column": col or "text",
                     "n": len(sc), "median": round(med, 4),
                     "pure_pct": round(pure, 1),
                     "threshold": round(thr[lang]["value"], 4),
                     "verdict": verdict})
        print(f"{path:58s} {str(col or 'text'):16s} {len(sc):>5} {med:>+8.3f} "
              f"{pure:>6.1f}%  {verdict}")

    OUT.write_text(json.dumps(
        {"scorer_version": SCORER_VERSION, "thresholds": thr,
         "n_per_column": a.n, "seed": a.seed,
         "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "results": rows}, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
