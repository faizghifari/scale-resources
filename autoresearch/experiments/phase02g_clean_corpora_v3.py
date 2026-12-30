"""Phase 02g: v3 clean corpora -- add a language gate and normalise scrape artifacts.

WHY v3 EXISTS
-------------
v2 (phase02e) removed English/German e-commerce spam, the lexicon tail and
length-conditioned repetition spam. Building minimal pairs on top of it surfaced
what those filters could not see: Indonesian and Malay internet text sitting
inside the "Balinese" corpus.

    "wah keren nih tutorialnya makasih yah mas ... ke blog ane http://..."
    "ane ngikutin saran agan, pake ind*mie goreng, bumbu 3/4 aja"
    "Makin canggih aja tekno nowadays nih"
    "Cuci Gudang Kunci Ring Pas 14 Mm ... jual harga tekiro"

None of these are English, so the EN_MARKERS filter cannot fire. They clear the
Balinese lexicon floor because Balinese, Indonesian and Malay share vocabulary,
and because of repeated homograph accidents: "ring" is Balinese for at/in but
also Indonesian "ringan" (light) and a ring spanner, and "sane" is Balinese for
which/who but also Malay for there.

WHAT WAS MEASURED BEFORE CHOOSING FILTERS
-----------------------------------------
Two candidate signals, each checked against the data rather than assumed.

  URL presence -- REJECTED as a filter. 0.94% of val documents contain a URL,
  but inspection shows they are mostly legitimate: Balinese news headlines from
  balitopnews.com, Balinese Wikipedia articles, a Balinese forum post opening
  "om swastiastu jro admin titiang saking bali". Filtering on URLs would delete
  good data to catch a little spam.

  Indonesian dominance (s_lexicon_ind - s_lexicon_self) -- ACCEPTED at >= 0.20.
  Every document in the 0.18-0.24 boundary band is Indonesian or Malay forum
  chat in the Kaskus register (ane/agan/ente) or Malay ("kalo saya batuk pon umi
  suh makan madu"). Not one legitimate Balinese document appears in that band,
  so the threshold is safe. Lower thresholds catch more junk but the band below
  0.10 starts to carry genuine Balinese, so 0.20 is kept deliberately
  conservative. This REVERSES v2's decision to skip this filter for Balinese;
  v2's reasoning (Balinese/Indonesian overlap is inherent, per phase00b) is
  correct about translation copy_rate but does not transfer to monolingual text,
  where a document scoring far higher against Indonesian than Balinese simply is
  Indonesian.

  LID -- ACCEPTED as a language gate, with a known limitation. GlotLID correctly
  labels genuine Balinese (p ~ 0.99-1.00) and correctly rejects the Betawi and
  Indonesian spam above as bew_latn / ind_latn. It is NOT sufficient alone: it
  labels short Indonesian chat as ban_latn with high confidence
  ("Makin canggih aja tekno nowadays nih" -> ban_latn p=0.994). So the two
  signals are unioned; each catches cases the other misses, and some short
  Indonesian chat still survives both. That residue is reported, not hidden.

The gate rejects only documents LID POSITIVELY assigns to a different language.
A None/uncertain label is kept, because the lexicon floor has already passed and
the corpus is dominated by short documents where LID is least reliable --
rejecting on low confidence would preferentially delete genuine short Balinese.

NORMALISATION (applied before filtering, so LID sees clean text)
    literal backslash-n     1.89% of documents  -- raw-scrape escaping artifact
    literal backslash-t     0.02%
    HTML entities/tags      0.04%
    runs of spaces          2.28%
These are defects in otherwise-good text, so they are repaired rather than used
as a reason to discard the document. Left alone they also cost tokenizer merges,
which is how a scraping artifact quietly becomes a modelling problem.

Writes: dataset/cpt/ban_clean_v3_{train,val}
        dataset/cpt/cbn_clean_v3_{train,val}
        dataset/cpt/jav_clean_v3
        experiments/results/phase02g_clean_v3.json
"""
import html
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
from lid_utils import check_text

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase02g_clean_v3.json"

IND_LEX = set(idn_to_target("balinese")) | set(idn_to_target("cirebonese"))
LEX = {"balinese": set(target_lexicon("balinese")),
       "cirebonese": set(target_lexicon("cirebonese"))}

# accepted LID labels per language; anything else that is POSITIVELY assigned is rejected
ACCEPT_LID = {"balinese": {"ban_latn"}, "cirebonese": {"jav_latn"}}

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
REPEAT_MIN_WORDS = 20
REPEAT_MAX_SHARE = 0.25
IND_DOM_DELTA = 0.20
MIN_CHARS_VAL = 100
MIN_WORDS_TRAIN = 5
SEED = 42

TAG_RE = re.compile(r"<[a-zA-Z/][^>]{0,40}>")
SPACE_RE = re.compile(r"[ \t ]{2,}")


def normalise(t):
    t = t.replace("\\n", "\n").replace("\\t", " ").replace("\\r", " ")
    t = html.unescape(t)
    t = TAG_RE.sub(" ", t)
    t = SPACE_RE.sub(" ", t)
    return t.strip()


def lex_score(text, lex):
    toks = [x for x in set(tokenize(text)) if len(x) >= 3]
    if not toks:
        return 0.0
    return sum(1 for x in toks if x in lex) / len(toks)


def reject(text, lang, for_val, lid_label):
    words = [w.lower() for w in tokenize(text)]
    n = len(words) or 1
    cnt = Counter(words)
    if sum(1 for w in words if w in EN_MARKERS) / n >= EN_MAX:
        return "en_spam"
    self_s = lex_score(text, LEX[lang])
    if self_s < S_LEX_MIN:
        return "low_lexicon"
    if len(words) >= REPEAT_MIN_WORDS and cnt and cnt.most_common(1)[0][1] / n >= REPEAT_MAX_SHARE:
        return "repetitive_spam"
    if lex_score(text, IND_LEX) - self_s >= IND_DOM_DELTA:
        return "indonesian_dominant"
    if lid_label and lid_label != "None" and lid_label not in ACCEPT_LID[lang]:
        return f"lid_other_language"
    if for_val:
        if len(text) < MIN_CHARS_VAL:
            return "too_short_for_val"
    elif len(words) < MIN_WORDS_TRAIN:
        return "too_short_for_train"
    return None


def build(name, sources, lang, n_val, out_train, out_val, report):
    print(f"=== {name} ===", flush=True)
    t0 = time.time()
    texts, seen = [], set()
    n_raw = 0
    for s in sources:
        p = ROOT / s
        if not p.exists():
            print(f"  missing {s}", flush=True)
            continue
        d = load_from_disk(str(p))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        for t in d["text"]:
            n_raw += 1
            t = normalise(t)
            k = t.strip()
            if k and k not in seen:
                seen.add(k)
                texts.append(t)
    print(f"  {n_raw:,} raw -> {len(texts):,} normalised+deduped", flush=True)

    labels = []
    for i, t in enumerate(texts):
        try:
            _, _, lab, _ = check_text(t, lang)
        except Exception:
            lab = None
        labels.append(str(lab) if lab is not None else "None")
        if (i + 1) % 50000 == 0:
            print(f"    lid {i+1:,}/{len(texts):,}", flush=True)
    lid_dist = Counter(labels)

    train_ok, val_ok, reasons = [], [], Counter()
    for t, lab in zip(texts, labels):
        r = reject(t, lang, False, lab)
        if r is None:
            train_ok.append(t)
        else:
            reasons[r] += 1
        if reject(t, lang, True, lab) is None:
            val_ok.append(t)

    rng = random.Random(SEED)
    n_val = min(n_val, max(0, len(val_ok) // 3))
    val = rng.sample(val_ok, n_val) if n_val else []
    vset = set(val)
    train = [t for t in train_ok if t not in vset]
    assert not (set(train) & vset), f"{name}: train/val overlap"

    Dataset.from_dict({"text": train}).save_to_disk(str(ROOT / out_train))
    Dataset.from_dict({"text": val}).save_to_disk(str(ROOT / out_val))
    print(f"  train {len(train):,}  val {len(val):,}  keep {len(train_ok)/max(1,len(texts)):.3f}", flush=True)
    print(f"  rejected: {dict(reasons.most_common())}", flush=True)
    print(f"  lid: {dict(lid_dist.most_common(5))}", flush=True)

    report[name] = {
        "sources": sources, "lang": lang, "raw_docs": n_raw,
        "normalised_deduped": len(texts), "train_docs": len(train), "val_docs": len(val),
        "keep_rate_train": round(len(train_ok) / max(1, len(texts)), 4),
        "rejected_by_reason": dict(reasons), "lid_distribution": dict(lid_dist.most_common(8)),
        "train_chars": sum(len(t) for t in train),
        "train_median_words": int(statistics.median([len(tokenize(t)) for t in train])) if train else 0,
        "out_train": out_train, "out_val": out_val,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return train


def main():
    t0 = time.time()
    report = {
        "exp": "phase02g_clean_corpora_v3",
        "created": datetime.now(timezone.utc).isoformat(),
        "supersedes": "phase02e (v2) -- adds LID language gate, Indonesian-dominance for "
                      "Balinese, and scrape-artifact normalisation",
        "filters": {
            "en_marker_frac_max": EN_MAX, "s_lexicon_min": S_LEX_MIN,
            "repetition": f"n_words>={REPEAT_MIN_WORDS} AND top_token_share>={REPEAT_MAX_SHARE}",
            "indonesian_dominant_delta": IND_DOM_DELTA,
            "lid_gate": "reject only if LID POSITIVELY assigns a non-accepted language; "
                        "None/uncertain is kept",
            "accepted_lid": {k: sorted(v) for k, v in ACCEPT_LID.items()},
        },
        "rejected_filters": {
            "url": "0.94% of val docs carry a URL but they are mostly legitimate Balinese "
                   "news/wiki/forum text. Filtering on URLs deletes good data.",
        },
        "known_residual": ("Short Indonesian chat that GlotLID mislabels as ban_latn with "
                           "high confidence and whose Indonesian-lexicon margin stays under "
                           "0.20 survives both gates. Example: 'Makin canggih aja tekno "
                           "nowadays nih' -> ban_latn p=0.994. Not filtered; recorded here."),
        "corpora": {},
    }

    build("balinese",
          ["dataset/cpt/bali_hq_no_val", "dataset/cpt/bali_hq_200k", "dataset/cpt/bali_valid_hq_5000"],
          "balinese", 5000, "dataset/cpt/ban_clean_v3_train", "dataset/cpt/ban_clean_v3_val",
          report["corpora"])
    build("cirebonese",
          ["dataset/cpt/cbn_hq_no_val", "dataset/cpt/cbn_hq_2k",
           "dataset/cpt/cbn_valid_hq_1000", "dataset/cpt/cbn_valid_hq_500"],
          "cirebonese", 200, "dataset/cpt/cbn_clean_v3_train", "dataset/cpt/cbn_clean_v3_val",
          report["corpora"])
    build("javanese_support", ["dataset/cpt/jav_cpt"], "cirebonese", 0,
          "dataset/cpt/jav_clean_v3", "dataset/cpt/jav_clean_v3_unused_val",
          report["corpora"])

    report["elapsed_s"] = round(time.time() - t0, 1)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n{'corpus':22s}{'train':>10s}{'val':>8s}{'keep':>8s}", flush=True)
    for k, v in report["corpora"].items():
        print(f"{k:22s}{v['train_docs']:>10,}{v['val_docs']:>8,}{v['keep_rate_train']:>8.3f}", flush=True)
    print("PHASE02G COMPLETE", flush=True)


if __name__ == "__main__":
    main()
