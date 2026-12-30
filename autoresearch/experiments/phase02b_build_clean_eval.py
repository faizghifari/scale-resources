"""Phase 02b: rebuild the Balinese evaluation set, which is contaminated.

WHY THIS EXISTS
---------------
dataset/cpt/bali_valid_hq_5000 -- the val set every perplexity number in this
project has been measured against, including the 28.388 base-checkpoint figure --
is 37% suspect and 23% outright English/German e-commerce keyword spam:

    "black ring with pattern bohemia ring ring stone ring snake nature pierre et cristal"
    "o ring gummi teile preise honda o ring o ring gags"
    "Rings, Ring Sets, Silver rings, Gold rings."

The cause is a genuine homograph. "ring" is a high-frequency Balinese function
word (at/in), so a jewelry-SEO page repeating "ring" a dozen times looks, to a
character-n-gram language ID model, like confident Balinese. The HQ filter that
built this split had no defence against it.

Measured contamination (20k sample each):
    bali_valid_hq_5000   37.0% spam-or-low-lexicon
    bali_hq_no_val        8.0% spam-or-low-lexicon

The asymmetry is what makes this recoverable: the training pool is comparatively
clean, so a trustworthy eval set can be rebuilt from it. Any PPL comparison run
against the old split is partly a measurement of how well a model fits English
jewelry spam, and differences between arms can easily be swamped by it.

WHAT THIS BUILDS
----------------
An exact partition of the cleaned real pool, so train and eval cannot overlap:

    bali_real_clean_val    5,000 docs  -- primary metric: held-out REAL Balinese
    bali_real_clean_train  remainder   -- the real-data control arm for Phase 02c

plus a synthetic held-out split carved out of Arm C and excluded from every
training budget:

    armc_val_5000          5,000 docs  -- diagnostic only, NOT the headline metric

The synthetic val split earns its place by separating two failure modes that
look identical in a single number: a model that scores badly on real Balinese
because it learned nothing, versus one that learned the synthetic distribution
faithfully but that distribution does not transfer. Only the second is an
interesting result about synthetic data, and without this split we cannot tell
them apart.

EVAL-SET FILTERS (stricter than the training filters, deliberately)
    en_marker_frac < 0.30   English/German function words + jewelry-SEO vocabulary
    s_lexicon     >= 0.15   same yardstick e2_generate applies to arms A/B
    len           >= 100    short fragments give noisy per-token PPL; the real
                            corpus is sentence-level (median 89 chars) so this
                            also holds document length closer to Arm C's
    exact dedup             within the split and against the training remainder

Training keeps the short documents -- they are fine to learn from. Only the
measurement needs the length floor.

Writes: dataset/cpt/bali_real_clean_{train,val}
        dataset/cpt/armc_val_5000
        experiments/results/phase02b_clean_eval.json
"""
import json
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_from_disk, Dataset

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from lexicon_utils import s_lexicon_score, tokenize

ROOT = Path("/home/haznitrama/scale-resources")
REAL_POOL = str(ROOT / "dataset/cpt/bali_hq_no_val")
OLD_VAL = str(ROOT / "dataset/cpt/bali_valid_hq_5000")
ARMC = str(ROOT / "dataset/synthetic_gen_parallel_clean")
ARMC_SPLIT = "clean_v1"

OUT_REAL_TRAIN = str(ROOT / "dataset/cpt/bali_real_clean_train")
OUT_REAL_VAL = str(ROOT / "dataset/cpt/bali_real_clean_val")
OUT_ARMC_VAL = str(ROOT / "dataset/cpt/armc_val_5000")
RESULTS = ROOT / "autoresearch/experiments/results/phase02b_clean_eval.json"

N_VAL = 5000
N_ARMC_VAL = 5000
MIN_CHARS_VAL = 100
S_LEX_MIN = 0.15
EN_MAX = 0.30
SEED = 42

# English/German function words plus the jewelry-SEO vocabulary that drives this
# specific contamination. "ring" is deliberately included: it is ambiguous alone,
# but a document where >=30% of tokens come from THIS set is not Balinese prose.
EN_MARKERS = set(
    "the and with for from this that ring rings silver gold gift gifts price preise "
    "teile und der die mit fur size shipping sale buy shop free new best top of in on "
    "at to a is are was were be been have has had will would can could should you your "
    "our their its it he she they we i not no yes all any more most other some such "
    "sterling jewelry jewellery necklace bracelet earrings pendant charm bead wedding "
    "engagement diamond gemstone crystal handmade custom bespoke unique kind".split()
)


def en_frac(text):
    w = [x.lower() for x in tokenize(text)]
    if not w:
        return 1.0
    return sum(1 for x in w if x in EN_MARKERS) / len(w)


def is_clean_for_eval(text):
    if len(text) < MIN_CHARS_VAL:
        return False
    if en_frac(text) >= EN_MAX:
        return False
    if s_lexicon_score(text, "balinese") < S_LEX_MIN:
        return False
    return True


def is_clean_for_train(text):
    # no length floor: short real documents are legitimate training signal
    if en_frac(text) >= EN_MAX:
        return False
    if s_lexicon_score(text, "balinese") < S_LEX_MIN:
        return False
    return True


def main():
    t0 = time.time()
    out = {
        "exp": "phase02b_clean_eval",
        "created": datetime.now(timezone.utc).isoformat(),
        "motivation": (
            "bali_valid_hq_5000 is 37% suspect / 23% English-German SEO spam, because "
            "'ring' is a high-frequency Balinese function word and jewelry-SEO pages "
            "repeating it are scored as confident Balinese by character-n-gram LID. "
            "Every prior PPL number in this project inherits that contamination."
        ),
        "filters": {
            "en_marker_frac_max": EN_MAX,
            "s_lexicon_min": S_LEX_MIN,
            "min_chars_val_only": MIN_CHARS_VAL,
        },
    }

    print("=== real pool ===", flush=True)
    pool = load_from_disk(REAL_POOL)
    texts = list(pool["text"])
    n_pool = len(texts)

    seen = set()
    keep_train, keep_val_candidates = [], []
    for t in texts:
        key = t.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        if not is_clean_for_train(t):
            continue
        keep_train.append(t)
        if len(t) >= MIN_CHARS_VAL and is_clean_for_eval(t):
            keep_val_candidates.append(t)

    print(f"pool {n_pool:,} -> deduped+clean {len(keep_train):,} "
          f"(eval-eligible {len(keep_val_candidates):,})", flush=True)

    rng = random.Random(SEED)
    val_texts = rng.sample(keep_val_candidates, min(N_VAL, len(keep_val_candidates)))
    val_set = set(val_texts)
    train_texts = [t for t in keep_train if t not in val_set]

    assert not (set(train_texts) & val_set), "real train/val overlap"

    Dataset.from_dict({"text": train_texts}).save_to_disk(OUT_REAL_TRAIN)
    Dataset.from_dict({"text": val_texts}).save_to_disk(OUT_REAL_VAL)
    print(f"wrote real train {len(train_texts):,} / val {len(val_texts):,}", flush=True)

    # how bad was the split we are replacing, on identical criteria?
    old = list(load_from_disk(OLD_VAL)["text"])
    old_bad = sum(1 for t in old if not is_clean_for_eval(t))

    out["real"] = {
        "pool": REAL_POOL,
        "pool_docs": n_pool,
        "after_dedup_and_clean": len(keep_train),
        "eval_eligible": len(keep_val_candidates),
        "train_docs": len(train_texts),
        "val_docs": len(val_texts),
        "train_chars": sum(len(t) for t in train_texts),
        "val_median_chars": int(statistics.median(len(t) for t in val_texts)),
        "old_val_rejected_by_same_filters": {
            "n": old_bad, "of": len(old), "rate": round(old_bad / len(old), 4),
        },
    }

    print("=== arm C held-out ===", flush=True)
    armc = load_from_disk(ARMC)[ARMC_SPLIT]
    idx = sorted(random.Random(SEED + 1).sample(range(len(armc)), N_ARMC_VAL))
    armc_val = armc.select(idx)
    Dataset.from_dict({"text": list(armc_val["balinese"])}).save_to_disk(OUT_ARMC_VAL)

    # leakage check: could any synthetic Balinese collide with real held-out text?
    armc_norm = {t.strip() for t in armc_val["text"]} if "text" in armc_val.column_names else {t.strip() for t in armc_val["balinese"]}
    leak_val = len(armc_norm & val_set)
    leak_train = len(armc_norm & set(train_texts))

    out["armc_val"] = {
        "source": f"{ARMC}[{ARMC_SPLIT}]",
        "docs": len(armc_val),
        "excluded_row_indices_path": str(ROOT / "dataset/cpt/armc_val_5000_indices.json"),
        "purpose": ("diagnostic only. Separates 'learned nothing' from 'learned the "
                    "synthetic distribution but it did not transfer to real Balinese'."),
        "exact_overlap_with_real_val": leak_val,
        "exact_overlap_with_real_train": leak_train,
    }
    Path(ROOT / "dataset/cpt/armc_val_5000_indices.json").write_text(json.dumps(idx))
    print(f"wrote armc val {len(armc_val):,}; leakage vs real val={leak_val} train={leak_train}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    print("PHASE02B COMPLETE", flush=True)


if __name__ == "__main__":
    main()
