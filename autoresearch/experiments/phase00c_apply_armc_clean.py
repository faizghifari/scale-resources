"""Phase 00c: apply the Arm C cleaning that the evidence supports -- and only that.

Phase 00b diagnosed the corpus against a human-corrected gold reference
(dataset/annotation/{ban,cbn}_sample_300, which carries annotator-corrected
target text). The result overturned the "too Indonesian" hypothesis:

  copy_rate (target word types also present in the Indonesian source)
      Arm C balinese   median 0.424      gold human-corrected  median 0.431
      Arm C cirebonese median 0.455      gold human-corrected  median 0.458

  The corpus is indistinguishable from human-corrected reference translations on
  this metric, and human correction barely moved it (0.4545 -> 0.4310), meaning
  the Indonesian overlap is INHERENT to id->ban/cbn translation -- these are
  related Austronesian languages with heavy shared and loaned vocabulary -- not a
  generation defect. Filtering copy_rate<=0.40 would have discarded 63% of the
  Balinese and 77% of the Cirebonese corpus for no reason. It is not applied.

Two filters ARE applied:

  1. REFUSAL -- 0.44% of documents are gpt-oss-120b refusals rendered into the
     target language ("Maaf, saya tidak bisa..." -> "tiang nenten nyidang nulung
     ajaka panjaluk"). These teach assistant-refusal register, not Balinese.
     Matched on the Indonesian source AND both targets, since a refusal can
     surface on either side.

  2. S_LEXICON TAIL -- documents whose target-lexicon coverage falls below the
     5th percentile of the human-corrected gold (ban 0.3333, cbn 0.2729). This
     is a deliberately conservative tail cut (1.5% ban / 0.4% cbn), not a
     distributional correction: the corpus median sits below gold (0.460 vs
     0.607 ban), but that gap is confounded by domain -- the gold sample is
     literary text while this corpus covers technical topics dense in proper
     nouns and loanwords, which depress lexicon coverage legitimately. Only the
     extreme tail is cut, where low coverage is unlikely to be topic-driven.

NOT applied and why:
  copy_rate  -- refuted above.
  LID        -- nothing to remove, and this is a POSITIVE result on both sides.
                balinese: all 40,000 sampled docs label ban_latn (p95 0.9999).
                cirebonese: all 40,000 label jav_latn (p95 0.9998), which is the
                intended behaviour -- glotlid has no Cirebonese class, and
                lid_utils deliberately accepts Javanese for Cirebonese because
                Cirebonese is widely treated as a Javanese dialect (the same
                rationale already used for priority7's discriminator and
                priority18's Javanese data mix). So LID does answer the question
                actually asked here: the Cirebonese output sits in the Javanese
                dialect continuum and is NOT drifting into Indonesian. What it
                cannot do is separate Cirebonese from standard Javanese -- a
                strictly narrower question, noted below.

A row is dropped only if it fails for a language we intend to use; since both
targets share one row, the union of failures is dropped and the per-language
counts are reported so the cost of that coupling is visible.

Writes: dataset/synthetic_gen_parallel_subsets  (adds split 'clean_v1')
        experiments/results/phase00c_armc_clean.json
"""
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_from_disk, DatasetDict

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from lexicon_utils import s_lexicon_score

DATA = "/home/haznitrama/scale-resources/dataset/synthetic_gen_parallel_subsets"
SRC_SPLIT = "filtered_heuristic"
NEW_SPLIT = "clean_v1"
OUT_DIR = Path("/home/haznitrama/scale-resources/dataset/synthetic_gen_parallel_clean")
RESULTS = Path("/home/haznitrama/scale-resources/autoresearch/experiments/results/phase00c_armc_clean.json")

# 5th percentile of human-corrected gold, measured in phase00b calibration
S_LEX_FLOOR = {"balinese": 0.3333, "cirebonese": 0.2729}

REFUSAL = re.compile(
    r"tidak dapat membantu|tidak bisa membantu|tidak dapat memberikan|maaf, saya|"
    r"saya tidak dapat|saya tidak bisa|saya tidak menemukan|sebagai model bahasa|"
    r"as an AI|I cannot help|I can't help|I'm sorry|"
    r"tiang nenten nyidang|kula ora bisa nulung",
    re.I,
)
HEAD = 800  # refusals appear at the start; bound the regex work


def main():
    t0 = time.time()
    ds = load_from_disk(DATA)[SRC_SPLIT]
    n0 = len(ds)
    print(f"source {SRC_SPLIT}: {n0:,} rows", flush=True)

    stats = {"refusal_id": 0, "refusal_ban": 0, "refusal_cbn": 0,
             "slex_ban": 0, "slex_cbn": 0}

    def keep(row):
        bad = False
        if REFUSAL.search(row["indonesian"][:HEAD]):
            stats["refusal_id"] += 1; bad = True
        if REFUSAL.search(row["balinese"][:HEAD]):
            stats["refusal_ban"] += 1; bad = True
        if REFUSAL.search(row["cirebonese"][:HEAD]):
            stats["refusal_cbn"] += 1; bad = True
        if bad:
            return False
        if s_lexicon_score(row["balinese"], "balinese") < S_LEX_FLOOR["balinese"]:
            stats["slex_ban"] += 1; bad = True
        if s_lexicon_score(row["cirebonese"], "cirebonese") < S_LEX_FLOOR["cirebonese"]:
            stats["slex_cbn"] += 1; bad = True
        return not bad

    cleaned = ds.filter(keep, num_proc=1, desc="cleaning")
    n1 = len(cleaned)
    print(f"kept {n1:,} / {n0:,} = {n1/n0:.4f}", flush=True)

    OUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    DatasetDict({NEW_SPLIT: cleaned}).save_to_disk(str(OUT_DIR))
    print(f"wrote {OUT_DIR} [{NEW_SPLIT}]", flush=True)

    # token projection using the per-language means measured earlier
    TOK = {"balinese": 472.0, "cirebonese": 470.3, "indonesian": 512.2}
    out = {
        "exp": "phase00c_armc_clean",
        "created": datetime.now(timezone.utc).isoformat(),
        "source": f"{DATA}[{SRC_SPLIT}]",
        "output": f"{OUT_DIR}[{NEW_SPLIT}]",
        "rows_before": n0, "rows_after": n1, "keep_rate": round(n1 / n0, 5),
        "removed_by_signal_nonexclusive": stats,
        "projected_tokens_M": {k: round(n1 * v / 1e6, 1) for k, v in TOK.items()},
        "filters_applied": {
            "refusal_regex": "matched on indonesian source and both targets, first 800 chars",
            "s_lexicon_floor": S_LEX_FLOOR,
        },
        "filters_deliberately_not_applied": {
            "copy_rate": ("REFUTED by gold calibration: Arm C median 0.424 (ban) / 0.455 (cbn) "
                          "vs human-corrected gold 0.431 / 0.458. Indonesian vocabulary overlap "
                          "is inherent to these language pairs, not a defect."),
            "lid": ("Nothing to cut, and a positive result both sides. ban: 100% ban_latn "
                    "(p95 0.9999). cbn: 100% jav_latn (p95 0.9998) -- intended, since glotlid "
                    "has no Cirebonese class and Cirebonese is treated as a Javanese dialect. "
                    "This confirms the cbn output is in the Javanese continuum and not drifting "
                    "into Indonesian; it cannot separate Cirebonese from standard Javanese."),
        },
        "OPEN_QUESTION": ("Cirebonese-vs-standard-Javanese. LID confirms the Javanese continuum "
                          "but by construction cannot go finer. s_lexicon against the cbn lexicon "
                          "runs 0.396 vs 0.548 for human-corrected gold, but that gap is "
                          "confounded by topic (technical corpus vs literary gold). No automatic "
                          "signal available here settles it. Resolve by drawing 300 docs from "
                          "THIS corpus through dataset/annotation's two-annotator pipeline, which "
                          "has never been pointed at it -- the same pipeline that produced the "
                          "gold used for calibration above."),
        "elapsed_s": round(time.time() - t0, 1),
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    print("PHASE00C COMPLETE", flush=True)


if __name__ == "__main__":
    main()
