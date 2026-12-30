"""v2 of priority13e, after direct inspection of its output found two real gaps:

1. self_bleu (BLEU n-gram precision) does NOT reliably catch rigid grammatical
   templates where only a proper noun / number varies -- e.g. latent 5317 (population
   stats: "X pada tahun Y memiliki penduduk sebanyak Z jiwa.") kept 1,182 entries
   after v1's filtering because different village names/numbers shift n-gram
   alignment enough that BLEU doesn't score it as highly self-similar, even though
   the GRAMMATICAL STRUCTURE is identical every time. Fixed with a dedicated
   "skeleton" detector: replace digit-runs with <NUM> and Title-Case word-runs with
   <PROPN>, then check what fraction of a latent's sample collapses onto a small
   number of dominant skeletons -- a structural check, not a lexical one.
2. The citation/boilerplate keyword regex was too narrow: it missed "Bibliography"
   (English), "Bacaan lebih lanjut"/"Bacaan selanjutnya" (phrasing variants of
   "further reading" the original list didn't include), and typo variants like
   "Cathetan suku" (should be "Catatan kaki"). Latent 285 (spider-citation
   boilerplate) survived v1 almost entirely intact as a result. Fixed by broadening
   the keyword list and adding a generic citation-STRUCTURE detector (publisher/page-
   abbreviation markers, "Lastname, Firstname (Year)" patterns without the overly
   strict single-initial assumption v1's regex had).

Stages (runs on the RAW full pool again, not on v1's already-filtered output, so the
report is a clean, complete before/after):
  1. Near-duplicate fingerprint dedup (unchanged from v1)
  2. Broadened citation/boilerplate filter (individual entry)
  3. Numeric-density filter (unchanged from v1)
  4. NEW: structural-template (skeleton) filter (individual entry, within-latent
     dominant-skeleton check)
  5. Latent-level residual self_bleu filter (unchanged from v1, as a final catch-all
     for whatever the more targeted stages 2/4 still miss)

Writes:
  exp/cache/gap_exemplar_pool_{ban,cbn}_filtered.json (OVERWRITES v1's output --
    this is the improved, final filtered pool)
  experiments/results/priority13f_exemplar_pool_filter_v2_report.json
"""
import json
import re
import sys
import unicodedata
from collections import defaultdict, Counter
from datetime import datetime, timezone

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, REPO_ROOT
from e4_intrinsic_eval import distinct_n, self_bleu

RESULTS_OUT = REPO_ROOT / "autoresearch" / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)

SELF_BLEU_LATENT_THRESHOLD = 0.3
DROP_LEADING_WORDS = 3
NUMERIC_TOKEN_FRAC_THRESHOLD = 0.25
SKELETON_DOMINANT_FRACTION_THRESHOLD = 0.30  # if >=30% of a latent's sample shares one skeleton, drop that skeleton's members

CITATION_PATTERN = re.compile(
    r"\b(rujukan|referensi|daftar\s*pustaka|pranala\s*luar|catatan\s*kaki|isbn|"
    r"catatan(?!\s*suku)|bacaan(\s+lebih)?\s*(lanjutan|selanjutnya)|lihat\s*pula|"
    r"bibliography|further\s*reading|diterbitkan\s*oleh|penerbit)\b", re.IGNORECASE
)
# generic "Lastname, Firstname ... (Year)" citation-structure signal (relaxed: any
# capitalized-word run before the parenthetical year, not just single initials)
AUTHOR_YEAR_PATTERN = re.compile(r"[A-Z][a-zA-Z'\-]+,\s+(?:[A-Z][a-zA-Z'\-.]*\s*){1,4}\(\d{4}\)")
PAGE_ABBREV_PATTERN = re.compile(r"\b(hlm\.|hal\.|vol\.|ed\.|pp\.)\s*\d", re.IGNORECASE)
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
    if PAGE_ABBREV_PATTERN.search(text):
        return True
    return False


def numeric_token_fraction(text):
    tokens = text.split()
    if not tokens:
        return 0.0
    n_numeric = sum(1 for t in tokens if DIGIT_PATTERN.search(t))
    return n_numeric / len(tokens)


def skeleton(text):
    """Word-level (not regex-charset-based) structural fingerprint: any token
    containing a digit -> <NUM>; any token starting with an uppercase letter
    (Python's str.isupper() is Unicode-aware, so this correctly handles accented/
    non-ASCII capitals like the "C" in "Arcais" or names with diacritics, unlike a
    fixed regex charset) -> <PROPN>; everything else (lowercase function/content
    words) kept as-is, lowercased. Two sentences with the SAME grammatical template
    but different names/numbers collapse to the same skeleton regardless of the
    specific script/diacritics used in the varying proper noun."""
    out = []
    for tok in text.split():
        core = tok.strip(".,;:!?()\"'‘’“”")
        if not core:
            continue
        if any(c.isdigit() for c in core):
            out.append("<NUM>")
        elif core[0].isupper():
            out.append("<PROPN>")
        else:
            out.append(core.lower())
    return " ".join(out)


def filter_pool(lang, pool):
    by_latent = defaultdict(list)
    for e in pool:
        by_latent[e["latent"]].append(e)

    report = {"lang": lang, "n_raw": len(pool), "stages": {}}

    # stage 1: near-duplicate fingerprint dedup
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

    # stage 2: broadened citation/boilerplate filter
    stage2_removed = 0
    after_stage2 = {}
    for lat, entries in after_stage1.items():
        kept = [e for e in entries if not is_citation_boilerplate(e["text"])]
        stage2_removed += len(entries) - len(kept)
        after_stage2[lat] = kept
    report["stages"]["2_citation_boilerplate_v2"] = {"removed": stage2_removed,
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

    # stage 4 (NEW): structural-template (skeleton) filter, per-latent.
    # A single dominant skeleton is a strong signal, but a "template FAMILY" (several
    # near-synonym variants of the same rigid structure, e.g. "memiliki penduduk
    # sebanyak" vs "...sebesar") fragments into many skeletons that never individually
    # cross a fixed threshold -- so also check CUMULATIVE coverage of the top-K most
    # common skeletons, which catches that fragmentation without needing fuzzy
    # skeleton merging.
    TOP_K_SKELETONS = 30
    CUMULATIVE_TOP_K_THRESHOLD = 0.20
    stage4_removed = 0
    after_stage4 = {}
    skeleton_hits = []
    for lat, entries in after_stage3.items():
        if len(entries) < 5:
            after_stage4[lat] = entries
            continue
        skels = [skeleton(e["text"]) for e in entries]
        counts = Counter(skels)
        n = len(entries)
        top = counts.most_common(TOP_K_SKELETONS)
        dominant_skel, dominant_count = top[0]
        dominant_frac = dominant_count / n
        cumulative_frac = sum(c for _, c in top) / n
        trigger = dominant_frac >= SKELETON_DOMINANT_FRACTION_THRESHOLD or cumulative_frac >= CUMULATIVE_TOP_K_THRESHOLD
        if trigger:
            skeleton_hits.append({
                "latent": lat, "n": n, "dominant_skeleton": dominant_skel[:100],
                "dominant_frac": round(dominant_frac, 3), "cumulative_top_k_frac": round(cumulative_frac, 3),
                "trigger": "dominant" if dominant_frac >= SKELETON_DOMINANT_FRACTION_THRESHOLD else "cumulative_top_k",
            })
            drop_skels = {s for s, _ in top}
            kept = [e for e, s in zip(entries, skels) if s not in drop_skels]
            stage4_removed += len(entries) - len(kept)
            after_stage4[lat] = kept
        else:
            after_stage4[lat] = entries
    report["stages"]["4_structural_template_skeleton"] = {
        "removed": stage4_removed,
        "remaining": sum(len(v) for v in after_stage4.values()),
        "n_latents_with_dominant_skeleton": len(skeleton_hits),
    }

    # stage 5: residual latent-level self_bleu catch-all (same as v1's stage 4)
    import random
    rng = random.Random(7)
    dropped_latents = []
    kept_latents = []
    final = []
    for lat, entries in after_stage4.items():
        if len(entries) < 5:
            dropped_latents.append({"latent": lat, "n": len(entries), "reason": "too_few_after_cleaning"})
            continue
        texts = [e["text"] for e in entries]
        sample = texts if len(texts) <= 40 else rng.sample(texts, 40)
        sb = self_bleu(sample, sample_size=40)
        if sb is not None and sb > SELF_BLEU_LATENT_THRESHOLD:
            dropped_latents.append({"latent": lat, "n": len(entries), "self_bleu": round(sb, 4), "reason": "residual_high_self_bleu"})
            continue
        kept_latents.append({"latent": lat, "n": len(entries), "self_bleu": round(sb, 4) if sb is not None else None})
        final.extend(entries)
    report["stages"]["5_latent_residual_self_bleu"] = {
        "removed": sum(d["n"] for d in dropped_latents),
        "remaining": len(final),
        "n_latents_dropped": len(dropped_latents),
        "n_latents_kept": len(kept_latents),
    }
    report["n_final"] = len(final)
    report["pct_of_raw_kept"] = round(100.0 * len(final) / len(pool), 1) if pool else 0.0
    report["skeleton_hits_detail"] = skeleton_hits
    report["dropped_latents_detail"] = dropped_latents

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
    return final, report


def main():
    overall = {"exp": "priority13f_exemplar_pool_filter_v2", "created": datetime.now(timezone.utc).isoformat(),
               "config": {
                   "self_bleu_latent_threshold": SELF_BLEU_LATENT_THRESHOLD,
                   "drop_leading_words_for_fingerprint": DROP_LEADING_WORDS,
                   "numeric_token_frac_threshold": NUMERIC_TOKEN_FRAC_THRESHOLD,
                   "skeleton_dominant_fraction_threshold": SKELETON_DOMINANT_FRACTION_THRESHOLD,
               },
               "per_lang": {}}
    for lang in ("ban", "cbn"):
        print(f"=== filtering {lang} pool (v2, from raw) ===", flush=True)
        pool = json.load(open(CACHE_DIR / f"gap_exemplar_pool_{lang}_full.json"))
        print(f"raw pool: {len(pool)}", flush=True)
        final, report = filter_pool(lang, pool)
        print(json.dumps({k: v for k, v in report.items() if k not in ("skeleton_hits_detail", "dropped_latents_detail")},
                          indent=2, ensure_ascii=False), flush=True)
        out_path = CACHE_DIR / f"gap_exemplar_pool_{lang}_filtered.json"
        out_path.write_text(json.dumps(final, indent=2, ensure_ascii=False))
        print(f"wrote {out_path} ({len(final)} entries)", flush=True)
        overall["per_lang"][lang] = report

    (RESULTS_OUT / "priority13f_exemplar_pool_filter_v2_report.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False)
    )
    print("wrote priority13f_exemplar_pool_filter_v2_report.json", flush=True)


if __name__ == "__main__":
    main()
