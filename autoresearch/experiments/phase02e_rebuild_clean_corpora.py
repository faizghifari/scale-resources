"""Phase 02e: rebuild every REAL corpus clean, and re-derive what depends on them.

WHAT THE AUDIT (phase02d) FOUND
-------------------------------
1. The "high-quality" Balinese sets are the CONTAMINATED ones. bali_hq_no_val,
   bali_hq_200k and bali_valid_hq_5000 all flag at ~43.7%: ~25% English/German
   e-commerce keyword spam, ~25% below the lexicon floor. The cause is a
   homograph -- "ring" is a high-frequency Balinese function word (at/in), so a
   jewelry-SEO page repeating it reads to character-n-gram LID as confident
   Balinese. The HQ filter that produced these splits selected FOR that spam.

2. The Cirebonese "high-quality" sets are ~60% Indonesian. cbn_hq_no_val,
   cbn_hq_2k, cbn_valid_hq_1000 and cbn_valid_hq_500 all show ind_latn as their
   TOP LID label, and inspection shows standard Indonesian poetry (KOLAM, DI
   KEBUN BINATANG, dated 1957) sitting alongside genuine Cirebonese schoolbook
   material. A Cirebonese perplexity measured on these is largely a measurement
   of Indonesian.

3. bali_cpt_705k / cbn_cpt_705k are NOT real text. Both hold exactly 491,113
   documents and are sentence-aligned translations of the same source articles
   (the same news story appears in both, doc for doc). They are an earlier
   machine-translation run. They are large and clean-looking, which makes them
   tempting and dangerous: using them would train a tokenizer on synthetic text
   and violate the frozen-tokenizer policy, and evaluating on them would measure
   synthetic-on-synthetic. They are excluded here for exactly that reason.

So the real resource position is far thinner than the directory listing suggests:
    real Balinese    196,404 docs, ~44% junk
    real Cirebonese    1,605 docs, ~50% Indonesian
That is the honest starting point, and it is worth stating plainly because it
determines what the research can and cannot claim.

FILTER CHOICES, AND THE ONE THAT WAS CORRECTED
----------------------------------------------
repetition: top_token_share >= 0.25 flags 31% of the Balinese corpus, but that
is mostly an artifact of document length -- the median real document is ~13
words, where one word occurring 4 times already crosses 0.25. Conditioning on
length separates the artifact from the defect:

        <5 words   100.0% flagged   (arithmetic, not contamination)
      5-10 words    39.4% flagged
     10-20 words    29.3% flagged
     20-50 words    24.7% flagged
       50+ words     1.4% flagged

    with n_words >= 20 the flag is 6.2% of the corpus and EVERY inspected
    example is unambiguous jewelry SEO ("3 ring binder,selfie ring light,promise
    ring,mood ring,opal ring..."). So the rule applied here is
    n_words >= 20 AND top_token_share >= 0.25, which is a clean spam detector
    rather than a length penalty.

This is the same discipline that saved the Arm C corpus in phase00b, where a
copy_rate filter that looked obviously correct would have destroyed 63% of the
data for no reason. Look at the distribution before setting the threshold.

ind_dominant (s_lexicon_indonesian - s_lexicon_self >= 0.20) is applied ONLY to
Cirebonese. It is not applied to Balinese: Balinese and Indonesian share heavy
Austronesian vocabulary, phase00b established that overlap is inherent rather
than a defect, and the Balinese corpora flag only 3-4% here anyway.

OUTPUTS
    dataset/cpt/ban_clean_v2_{train,val}
    dataset/cpt/cbn_clean_v2_{train,val}
    dataset/cpt/jav_clean_v2              (tokenizer support for Cirebonese)
    experiments/results/phase02e_clean_corpora.json

jav_cpt is kept as tokenizer support for Cirebonese. It is judged real: 729,250
documents, no parallel twin, 95% jav_latn, and its content is community-published
Javanese (Wikipedia, Suriname-Javanese scripture) rather than output of this
project's own generation pipeline. That is a judgement call and it is recorded
here as one.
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

from datasets import load_from_disk, Dataset

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from lexicon_utils import tokenize, target_lexicon, idn_to_target

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase02e_clean_corpora.json"

IND_LEX = set(idn_to_target("balinese")) | set(idn_to_target("cirebonese"))
BAN_LEX = set(target_lexicon("balinese"))
CBN_LEX = set(target_lexicon("cirebonese"))

EN_MARKERS = set(
    "the and with for from this that ring rings silver gold gift gifts price preise "
    "teile und der die mit fur size shipping sale buy shop free new best top of in on "
    "at to a is are was were be been have has had will would can could should you your "
    "our their its it he she they we i not no yes all any more most other some such "
    "sterling jewelry jewellery necklace bracelet earrings pendant charm bead wedding "
    "engagement diamond gemstone crystal handmade custom bespoke unique kind cheap "
    "discount order online store product review click here home page contact about".split()
)

EN_MAX = 0.30
S_LEX_MIN = 0.15
REPEAT_MIN_WORDS = 20      # below this, top_token_share is a length artifact
REPEAT_MAX_SHARE = 0.25
IND_DOM_DELTA = 0.20       # Cirebonese only
MIN_CHARS_VAL = 100
MIN_WORDS_TRAIN = 5
SEED = 42

N_VAL_BAN = 5000
N_VAL_CBN = 200            # real Cirebonese is tiny; sized after filtering


def lex_score(text, lex):
    toks = [t for t in set(tokenize(text)) if len(t) >= 3]
    if not toks:
        return 0.0
    return sum(1 for t in toks if t in lex) / len(toks)


def analyse(text, self_lex):
    words = [w.lower() for w in tokenize(text)]
    n = len(words) or 1
    cnt = Counter(words)
    return {
        "n_words": len(words),
        "en": sum(1 for w in words if w in EN_MARKERS) / n,
        "self": lex_score(text, self_lex),
        "ind": lex_score(text, IND_LEX),
        "top_share": (cnt.most_common(1)[0][1] / n) if cnt else 0.0,
    }


def reject_reason(text, self_lex, lang, for_val):
    a = analyse(text, self_lex)
    if a["en"] >= EN_MAX:
        return "en_spam"
    if a["self"] < S_LEX_MIN:
        return "low_lexicon"
    if a["n_words"] >= REPEAT_MIN_WORDS and a["top_share"] >= REPEAT_MAX_SHARE:
        return "repetitive_spam"
    if lang == "cirebonese" and a["ind"] - a["self"] >= IND_DOM_DELTA:
        return "indonesian_dominant"
    if for_val:
        if len(text) < MIN_CHARS_VAL:
            return "too_short_for_val"
    else:
        if a["n_words"] < MIN_WORDS_TRAIN:
            return "too_short_for_train"
    return None


def build(name, sources, lang, self_lex, n_val, out_train, out_val, report):
    print(f"=== {name} ===", flush=True)
    texts, seen = [], set()
    n_raw = 0
    for s in sources:
        p = ROOT / s
        if not p.exists():
            print(f"  missing {s}, skipping", flush=True)
            continue
        d = load_from_disk(str(p))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        for t in d["text"]:
            n_raw += 1
            k = t.strip()
            if k and k not in seen:
                seen.add(k)
                texts.append(t)
    print(f"  {n_raw:,} raw -> {len(texts):,} deduped", flush=True)

    train_ok, val_ok, reasons = [], [], Counter()
    for t in texts:
        r_tr = reject_reason(t, self_lex, lang, for_val=False)
        if r_tr is None:
            train_ok.append(t)
        else:
            reasons[r_tr] += 1
        if reject_reason(t, self_lex, lang, for_val=True) is None:
            val_ok.append(t)

    rng = random.Random(SEED)
    n_val = min(n_val, max(0, len(val_ok) // 3))   # never take more than a third for val
    val = rng.sample(val_ok, n_val) if n_val else []
    vset = set(val)
    train = [t for t in train_ok if t not in vset]
    assert not (set(train) & vset), f"{name}: train/val overlap"

    Dataset.from_dict({"text": train}).save_to_disk(str(ROOT / out_train))
    Dataset.from_dict({"text": val}).save_to_disk(str(ROOT / out_val))
    print(f"  train {len(train):,}  val {len(val):,}  "
          f"(kept {len(train_ok)/max(1,len(texts)):.3f} of deduped)", flush=True)
    print(f"  rejected: {dict(reasons.most_common())}", flush=True)

    report[name] = {
        "sources": sources, "lang": lang,
        "raw_docs": n_raw, "deduped_docs": len(texts),
        "train_docs": len(train), "val_docs": len(val),
        "keep_rate_train": round(len(train_ok) / max(1, len(texts)), 4),
        "rejected_by_reason": dict(reasons),
        "train_chars": sum(len(t) for t in train),
        "val_chars": sum(len(t) for t in val),
        "train_median_words": int(statistics.median([len(tokenize(t)) for t in train])) if train else 0,
        "out_train": out_train, "out_val": out_val,
    }
    return train, val


def main():
    t0 = time.time()
    report = {
        "exp": "phase02e_rebuild_clean_corpora",
        "created": datetime.now(timezone.utc).isoformat(),
        "excluded_and_why": {
            "dataset/cpt/bali_cpt_705k": (
                "SYNTHETIC. 491,113 docs, sentence-aligned twin of cbn_cpt_705k -- the "
                "same source articles translated into both languages. Excluded from "
                "tokenizer training and from all evaluation."),
            "dataset/cpt/cbn_cpt_705k": "SYNTHETIC. Parallel twin of bali_cpt_705k.",
        },
        "filters": {
            "en_marker_frac_max": EN_MAX,
            "s_lexicon_min": S_LEX_MIN,
            "repetition": f"n_words>={REPEAT_MIN_WORDS} AND top_token_share>={REPEAT_MAX_SHARE}",
            "indonesian_dominant_delta": f"{IND_DOM_DELTA} (Cirebonese only)",
            "min_chars_val": MIN_CHARS_VAL,
            "min_words_train": MIN_WORDS_TRAIN,
        },
        "corpora": {},
    }

    build("balinese",
          ["dataset/cpt/bali_hq_no_val", "dataset/cpt/bali_hq_200k",
           "dataset/cpt/bali_valid_hq_5000"],
          "balinese", BAN_LEX, N_VAL_BAN,
          "dataset/cpt/ban_clean_v2_train", "dataset/cpt/ban_clean_v2_val",
          report["corpora"])

    build("cirebonese",
          ["dataset/cpt/cbn_hq_no_val", "dataset/cpt/cbn_hq_2k",
           "dataset/cpt/cbn_valid_hq_1000", "dataset/cpt/cbn_valid_hq_500"],
          "cirebonese", CBN_LEX, N_VAL_CBN,
          "dataset/cpt/cbn_clean_v2_train", "dataset/cpt/cbn_clean_v2_val",
          report["corpora"])

    # Javanese: tokenizer support only, no val split needed
    build("javanese_support",
          ["dataset/cpt/jav_cpt"],
          "cirebonese", CBN_LEX, 0,
          "dataset/cpt/jav_clean_v2", "dataset/cpt/jav_clean_v2_unused_val",
          report["corpora"])

    report["elapsed_s"] = round(time.time() - t0, 1)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"\n{'corpus':22s}{'train':>10s}{'val':>8s}{'keep':>8s}", flush=True)
    for k, v in report["corpora"].items():
        print(f"{k:22s}{v['train_docs']:>10,}{v['val_docs']:>8,}{v['keep_rate_train']:>8.3f}", flush=True)
    print("PHASE02E COMPLETE", flush=True)


if __name__ == "__main__":
    main()
