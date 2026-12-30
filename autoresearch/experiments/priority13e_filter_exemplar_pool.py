"""Follow-up to the diversity audit: raw full-scale exemplar pools (ban=798,123,
cbn=1,028,944) contain real low-quality content that survived e1_dump_gap_exemplar_pool
-style EXACT-STRING dedup. Two distinct failure modes found by inspection:

  1. Near-identical text with minor surface variation (diacritic typos, a differing
     leading section-header word like "Rujukan"/"Referensi"/"Cathetan suku") --
     e.g. the SAME spider-taxonomy citation repeated across many Wikipedia stub
     articles. Exact-string dedup misses these because a few characters differ.
  2. Genuinely different content (different village names/numbers/people) but locked
     into a rigid template ("X pada tahun Y memiliki penduduk sebanyak Z jiwa.") --
     not a dedup bug, a real diversity/quality problem: these are legitimately
     distinct facts but contribute almost nothing to generation diversity.

This script applies FOUR filter stages, cheapest/most targeted first:
  1. Near-duplicate fingerprint dedup (fast, O(n)): normalize text (lowercase, strip
     digits, fold diacritics to base letters, drop the first few words to neutralize
     leading-header variation), hash the result, keep only the highest-activation
     entry per fingerprint group. Targets failure mode 1 specifically.
  2. Citation/reference-boilerplate heuristic (regex/keyword density): drops entries
     dominated by citation vocabulary ("Rujukan", "Referensi", "Daftar pustaka",
     "Pranala luar", "Catatan kaki", "ISBN", parenthetical 4-digit years next to
     Capitalized author-like names).
  3. Numeric-density heuristic: drops entries where too high a fraction of tokens
     contain a digit (catches population/statistics/date-table-style boilerplate that
     isn't citation-flagged but is still low linguistic value).
  4. Latent-level structural-templating filter (reuses e4_intrinsic_eval.self_bleu,
     same metric/threshold already used to diagnose this): AFTER stages 1-3 clean the
     per-latent sample, recompute self_bleu; drop entire latents that remain above
     0.3 (well above the ~0.07 self_bleu of actual generated text) -- this targets
     failure mode 2, which stages 1-3 cannot fix since the content really is distinct.

Writes:
  exp/cache/gap_exemplar_pool_{ban,cbn}_filtered.json (the cleaned pool)
  experiments/results/priority13e_exemplar_pool_filter_report.json (stage-by-stage
    removal counts and before/after diversity metrics, per language)
"""
import json
import re
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, REPO_ROOT
from e4_intrinsic_eval import distinct_n, self_bleu

RESULTS_OUT = REPO_ROOT / "autoresearch" / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)

SELF_BLEU_LATENT_THRESHOLD = 0.3
DROP_LEADING_WORDS = 3
NUMERIC_TOKEN_FRAC_THRESHOLD = 0.25

CITATION_PATTERN = re.compile(
    r"\b(rujukan|referensi|daftar pustaka|pranala luar|catatan kaki|isbn|catatan|"
    r"bacaan lanjutan|lihat pula)\b", re.IGNORECASE
)
AUTHOR_YEAR_PATTERN = re.compile(r"[A-Z][a-z]+,\s+[A-Z]\.?\s*(?:[A-Z]\.?\s*)?\(\d{4}\)")
DIGIT_PATTERN = re.compile(r"\d")


def strip_diacritics(s):
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def near_dup_fingerprint(text):
    t = strip_diacritics(text.lower())
    t = re.sub(r"\d+", "", t)
    t = re.sub(r"[^\w\s]", " ", t)
    words = t.split()
    if len(words) > DROP_LEADING_WORDS:
        words = words[DROP_LEADING_WORDS:]
    return " ".join(words)


def is_citation_boilerplate(text):
    if CITATION_PATTERN.search(text):
        return True
    if AUTHOR_YEAR_PATTERN.search(text):
        return True
    return False


def numeric_token_fraction(text):
    tokens = text.split()
    if not tokens:
        return 0.0
    n_numeric = sum(1 for t in tokens if DIGIT_PATTERN.search(t))
    return n_numeric / len(tokens)


def filter_pool(lang, pool):
    by_latent = defaultdict(list)
    for e in pool:
        by_latent[e["latent"]].append(e)

    report = {"lang": lang, "n_raw": len(pool), "stages": {}}

    # stage 1: near-duplicate fingerprint dedup, WITHIN each latent (keep highest activation)
    stage1_removed = 0
    after_stage1 = {}
    for lat, entries in by_latent.items():
        seen_fp = {}
        for e in entries:
            fp = near_dup_fingerprint(e["text"])
            if fp not in seen_fp or e["activation"] > seen_fp[fp]["activation"]:
                if fp in seen_fp:
                    stage1_removed += 1
                seen_fp[fp] = e
            else:
                stage1_removed += 1
        after_stage1[lat] = list(seen_fp.values())
    report["stages"]["1_near_dup_fingerprint"] = {"removed": stage1_removed,
                                                     "remaining": sum(len(v) for v in after_stage1.values())}

    # stage 2: citation/reference boilerplate
    stage2_removed = 0
    after_stage2 = {}
    for lat, entries in after_stage1.items():
        kept = [e for e in entries if not is_citation_boilerplate(e["text"])]
        stage2_removed += len(entries) - len(kept)
        after_stage2[lat] = kept
    report["stages"]["2_citation_boilerplate"] = {"removed": stage2_removed,
                                                     "remaining": sum(len(v) for v in after_stage2.values())}

    # stage 3: numeric-density
    stage3_removed = 0
    after_stage3 = {}
    for lat, entries in after_stage2.items():
        kept = [e for e in entries if numeric_token_fraction(e["text"]) <= NUMERIC_TOKEN_FRAC_THRESHOLD]
        stage3_removed += len(entries) - len(kept)
        after_stage3[lat] = kept
    report["stages"]["3_numeric_density"] = {"removed": stage3_removed,
                                                "remaining": sum(len(v) for v in after_stage3.values())}

    # stage 4: latent-level structural templating (recomputed self_bleu on CLEANED sample)
    import random
    rng = random.Random(7)
    dropped_latents = []
    kept_latents = []
    final = []
    for lat, entries in after_stage3.items():
        if len(entries) < 5:
            dropped_latents.append({"latent": lat, "n": len(entries), "reason": "too_few_after_cleaning"})
            continue
        texts = [e["text"] for e in entries]
        sample = texts if len(texts) <= 40 else rng.sample(texts, 40)
        sb = self_bleu(sample, sample_size=40)
        if sb is not None and sb > SELF_BLEU_LATENT_THRESHOLD:
            dropped_latents.append({"latent": lat, "n": len(entries), "self_bleu": round(sb, 4), "reason": "structural_template"})
            continue
        kept_latents.append({"latent": lat, "n": len(entries), "self_bleu": round(sb, 4) if sb is not None else None})
        final.extend(entries)
    report["stages"]["4_latent_structural_template"] = {
        "removed": sum(d["n"] for d in dropped_latents),
        "remaining": len(final),
        "n_latents_dropped": len(dropped_latents),
        "n_latents_kept": len(kept_latents),
    }
    report["n_final"] = len(final)
    report["pct_of_raw_kept"] = round(100.0 * len(final) / len(pool), 1) if pool else 0.0

    # before/after diversity check on a global sample
    global_sample_before = pool if len(pool) <= 2000 else rng.sample(pool, 2000)
    global_sample_after = final if len(final) <= 2000 else rng.sample(final, 2000)
    report["global_diversity_before"] = {
        "distinct2": round(distinct_n([e["text"] for e in global_sample_before], 2), 4),
        "self_bleu": round(self_bleu([e["text"] for e in global_sample_before], sample_size=2000) or 0, 4),
    }
    report["global_diversity_after"] = {
        "distinct2": round(distinct_n([e["text"] for e in global_sample_after], 2), 4),
        "self_bleu": round(self_bleu([e["text"] for e in global_sample_after], sample_size=2000) or 0, 4),
    }
    return final, report, dropped_latents


def main():
    overall = {"exp": "priority13e_exemplar_pool_filter", "created": datetime.now(timezone.utc).isoformat(),
               "config": {
                   "self_bleu_latent_threshold": SELF_BLEU_LATENT_THRESHOLD,
                   "drop_leading_words_for_fingerprint": DROP_LEADING_WORDS,
                   "numeric_token_frac_threshold": NUMERIC_TOKEN_FRAC_THRESHOLD,
               },
               "per_lang": {}}
    for lang in ("ban", "cbn"):
        print(f"=== filtering {lang} pool ===", flush=True)
        pool = json.load(open(CACHE_DIR / f"gap_exemplar_pool_{lang}_full.json"))
        print(f"raw pool: {len(pool)}", flush=True)
        final, report, dropped_latents = filter_pool(lang, pool)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        out_path = CACHE_DIR / f"gap_exemplar_pool_{lang}_filtered.json"
        out_path.write_text(json.dumps(final, indent=2, ensure_ascii=False))
        print(f"wrote {out_path} ({len(final)} entries)", flush=True)
        overall["per_lang"][lang] = report
        overall["per_lang"][lang]["dropped_latents_detail"] = dropped_latents

    (RESULTS_OUT / "priority13e_exemplar_pool_filter_report.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False)
    )
    print("wrote priority13e_exemplar_pool_filter_report.json", flush=True)


if __name__ == "__main__":
    main()
