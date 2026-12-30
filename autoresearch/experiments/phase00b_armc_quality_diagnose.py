"""Phase 00b: diagnose Arm C quality defects beyond template contamination.

Phase 00 showed the corpus is structurally diverse (self-BLEU 0.028, opening
top-30 share 0.0002) -- it is not templated. But diversity says nothing about
whether the text is actually IN the target language. Two suspected defects:

  1. REFUSALS. Confirmed: 0.3996% of docs are gpt-oss-120b refusals translated
     into ban/cbn ("Maaf, saya tidak bisa..." -> "tiang nenten nyidang nulung
     ajaka panjaluk"). Pure noise -- teaches assistant-refusal register.

  2. INSUFFICIENT TRANSLATION. The corpus was produced by asking a model to
     render Indonesian text into Balinese/Cirebonese. Where the model failed or
     hedged, the output stays largely Indonesian. Because the corpus is PARALLEL
     we can measure this directly rather than infer it: compare each target text
     against its own Indonesian source. A genuine translation shares content but
     not vocabulary; an ungenuine one shares vocabulary.

This is a DIAGNOSIS pass -- it characterises distributions and reports what each
candidate threshold would cost, but deliberately writes no filtered dataset.
Thresholds get chosen from the evidence, then applied in a separate pass. That
ordering is deliberate: the Arm A pool filtering earlier this project went wrong
three times precisely because thresholds were set before the distributions were
looked at.

Signals computed per document (on a sample; LID is the expensive one):
  s_lexicon      -- fraction of unique >=3-char tokens present in the target
                    lexicon. Same function and same 0.15 pass threshold that
                    e2_generate.py already applies to arms A/B, so arms stay
                    comparable on the same yardstick.
  jaccard_vs_id  -- word-set Jaccard between the target text and ITS OWN
                    Indonesian source. High = barely translated.
  copy_rate      -- fraction of target word types that appear verbatim in the
                    source. Directional and more interpretable than Jaccard for
                    "how much of this is just the Indonesian".
  lid            -- glotlid/fasttext label + probability via the project's
                    existing lid_utils.check_text.
  refusal        -- regex over the Indonesian source and the target.

Writes: experiments/results/phase00b_armc_quality.json
"""
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_from_disk

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from lexicon_utils import s_lexicon_score, tokenize
from lid_utils import check_text

DATA = "/home/haznitrama/scale-resources/dataset/synthetic_gen_parallel_subsets"
SPLIT = "filtered_heuristic"
RESULTS = Path("/home/haznitrama/scale-resources/autoresearch/experiments/results/phase00b_armc_quality.json")

N_SAMPLE = 40000          # full battery incl. LID
SEED = 42
S_LEXICON_PASS = 0.15     # identical to e2_generate.py, so arms share a yardstick

REFUSAL = re.compile(
    r"tidak dapat membantu|tidak bisa membantu|tidak dapat memberikan|maaf, saya|"
    r"saya tidak dapat|saya tidak bisa|saya tidak menemukan|sebagai model bahasa|"
    r"as an AI|I cannot help|I can't help|I'm sorry",
    re.I,
)

LANG_OF = {"balinese": "balinese", "cirebonese": "cirebonese"}


def word_set(text):
    return {t for t in tokenize(text) if len(t) >= 3}


def pct(xs, q):
    return round(statistics.quantiles(xs, n=100)[q - 1], 4)


def describe(xs, name):
    return {"name": name, "n": len(xs), "mean": round(statistics.mean(xs), 4),
            "p05": pct(xs, 5), "p25": pct(xs, 25), "median": round(statistics.median(xs), 4),
            "p75": pct(xs, 75), "p95": pct(xs, 95)}


def main():
    print(f"loading {DATA}[{SPLIT}]", flush=True)
    ds = load_from_disk(DATA)[SPLIT]
    n_rows = len(ds)
    idx = sorted(random.Random(SEED).sample(range(n_rows), N_SAMPLE))
    sub = ds.select(idx)
    print(f"sampled {N_SAMPLE:,} of {n_rows:,}", flush=True)

    out = {
        "exp": "phase00b_armc_quality",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"data": f"{DATA}[{SPLIT}]", "rows_total": n_rows,
                   "n_sample": N_SAMPLE, "seed": SEED,
                   "s_lexicon_pass_threshold": S_LEXICON_PASS,
                   "note": "diagnosis only -- writes no filtered dataset"},
        "languages": {},
    }

    t0 = time.time()
    id_texts = list(sub["indonesian"])
    id_sets = [word_set(t) for t in id_texts]
    id_refusal = [bool(REFUSAL.search(t[:800])) for t in id_texts]
    print(f"indonesian side prepared ({time.time()-t0:.0f}s)", flush=True)

    for lang in ["balinese", "cirebonese"]:
        print(f"=== {lang} ===", flush=True)
        t1 = time.time()
        texts = list(sub[lang])
        slex, jac, copy, refusal, lid_ok, lid_labels, lid_prob = [], [], [], [], [], Counter(), []
        for i, t in enumerate(texts):
            slex.append(s_lexicon_score(t, lang))
            ws = word_set(t)
            inter = len(ws & id_sets[i])
            union = len(ws | id_sets[i]) or 1
            jac.append(inter / union)
            copy.append(inter / (len(ws) or 1))
            refusal.append(bool(REFUSAL.search(t[:800])) or id_refusal[i])
            ok, reason, label, prob = check_text(t, lang)
            lid_ok.append(bool(ok))
            lid_labels[str(label)] += 1
            lid_prob.append(float(prob))
            if (i + 1) % 10000 == 0:
                print(f"  {i+1:,}/{len(texts):,} ({time.time()-t1:.0f}s)", flush=True)

        n = len(texts)
        entry = {
            "distributions": {
                "s_lexicon": describe(slex, "s_lexicon"),
                "jaccard_vs_id_source": describe(jac, "jaccard_vs_id_source"),
                "copy_rate_from_id_source": describe(copy, "copy_rate_from_id_source"),
                "lid_prob": describe(lid_prob, "lid_prob"),
            },
            "flags": {
                "refusal_rate": round(sum(refusal) / n, 5),
                "lid_pass_rate": round(sum(lid_ok) / n, 5),
                "s_lexicon_below_0.15_rate": round(sum(1 for x in slex if x < S_LEXICON_PASS) / n, 5),
            },
            "lid_top_labels": dict(lid_labels.most_common(8)),
            "elapsed_s": round(time.time() - t1, 1),
        }

        # what would each candidate filter cost, and do the signals agree?
        sweep = {}
        for name, keep_fn in [
            ("lid_only", lambda i: lid_ok[i]),
            ("s_lexicon>=0.15", lambda i: slex[i] >= 0.15),
            ("s_lexicon>=0.20", lambda i: slex[i] >= 0.20),
            ("copy_rate<=0.50", lambda i: copy[i] <= 0.50),
            ("copy_rate<=0.40", lambda i: copy[i] <= 0.40),
            ("not_refusal", lambda i: not refusal[i]),
            ("COMBINED lid+slex0.15+copy0.50+norefusal",
             lambda i: lid_ok[i] and slex[i] >= 0.15 and copy[i] <= 0.50 and not refusal[i]),
            ("COMBINED strict lid+slex0.20+copy0.40+norefusal",
             lambda i: lid_ok[i] and slex[i] >= 0.20 and copy[i] <= 0.40 and not refusal[i]),
        ]:
            kept = sum(1 for i in range(n) if keep_fn(i))
            sweep[name] = {"keep_rate": round(kept / n, 5),
                           "projected_kept_docs": int(round(kept / n * n_rows)),
                           "projected_tokens_M": round(kept / n * n_rows * (472.0 if lang == "balinese" else 470.3) / 1e6, 1)}
        entry["filter_sweep"] = sweep

        # worked examples at the extremes, so thresholds can be sanity-checked by eye
        order_copy = sorted(range(n), key=lambda i: -copy[i])
        entry["examples_highest_copy_rate"] = [
            {"copy_rate": round(copy[i], 3), "s_lexicon": round(slex[i], 3),
             "lid_ok": lid_ok[i],
             "id_source": id_texts[i][:170], "target": texts[i][:170]}
            for i in order_copy[:4]
        ]
        order_low_slex = sorted(range(n), key=lambda i: slex[i])
        entry["examples_lowest_s_lexicon"] = [
            {"copy_rate": round(copy[i], 3), "s_lexicon": round(slex[i], 3),
             "lid_ok": lid_ok[i], "target": texts[i][:170]}
            for i in order_low_slex[:3]
        ]

        out["languages"][lang] = entry
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"  refusal={entry['flags']['refusal_rate']:.4f} "
              f"lid_pass={entry['flags']['lid_pass_rate']:.4f} "
              f"slex_median={entry['distributions']['s_lexicon']['median']} "
              f"copy_median={entry['distributions']['copy_rate_from_id_source']['median']}", flush=True)

    RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\n=== FILTER SWEEP (keep rates) ===", flush=True)
    for lang, e in out["languages"].items():
        print(f"  {lang}:", flush=True)
        for k, v in e["filter_sweep"].items():
            print(f"    {k:46s} keep={v['keep_rate']:.4f}  -> {v['projected_tokens_M']:>7.1f}M tokens", flush=True)
    print("PHASE00B COMPLETE", flush=True)


if __name__ == "__main__":
    main()
