"""s_disc -- the discriminative language score from phase60, packaged for reuse.

`s_lexicon` (lexicon_utils.s_lexicon_score) is a COVERAGE score and phase55 showed
it is INVERTED on Cirebonese: it rates real Javanese (0.4527) above real Cirebonese
(0.4015). phase58 tried to fix that by deleting 135 contaminated lexicon entries and
the margin only moved -0.0512 -> -0.0297. It cannot be fixed that way, because
Cirebonese and Javanese legitimately share 3,468 of their attested entries.

phase60 replaced the functional form instead. Each lexicon entry is weighted by its
smoothed log document-frequency ratio, and the score is the mean weight over the
document's in-lexicon tokens:

    w(token) = log( rate_target(token) / max(rate_contaminant, rate_screen) )

Measured separation (target minus nearest confusable), phase60:

    scorer              cbn vs jav      ban vs id
    s_lexicon            -0.0512 INV     +0.3372
    phase58 purified     -0.0297 INV     +0.3382
    S_disc_3             +1.2877 OK      +5.5014 OK

The THIRD language is load-bearing, not a refinement. Without the Indonesian screen
the Cirebonese scorer rates real Indonesian +2.7865 against real Cirebonese +3.0394
-- a 0.25 margin, i.e. very nearly an Indonesian-ness detector, which is exactly the
failure phase56 warned about. With it, Indonesian drops to -0.3878.

SCOPE, and it matters: this fixes LANGUAGE discrimination only. Its AUC against
phase51's judge-labelled quality strata is 0.5015 -- chance. It is NOT a quality
filter and must not be used as one; per FINDINGS 11c, five quality instruments have
been tested and five have failed. It does, however, remove s_lexicon's active
anti-correlation with quality (AUC 0.4147), so it is no longer selecting bad text.

Threshold: the default is 0.0, i.e. the sign of the log-ratio. A document scores
positive when its vocabulary leans toward the target rather than the nearest
confusable language. The real-corpus anchors above give the headroom on each side.

2026-09-02: `screen` became a LIST and Sundanese was added to both languages.
Cirebonese previously contrasted only against Javanese and Indonesian, so
Sundanese output scored as excellent Cirebonese -- the worst case observed was
+2.675 against a real-corpus anchor of +1.212 (F35). Rescoring the generator
bake-off under the fix REORDERED it: the SEA-LION candidates lost ~50-60% of
their median, the Qwen candidates ~25%, and the ranking inverted (F36).
Anything comparing s_disc numbers must check SCORER_VERSION first.
"""
from __future__ import annotations

import collections
import json
import math
import re
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
DICT = ROOT / "dict"
CACHE = ROOT / "autoresearch/exp/cache/s_disc_weights"

WORD = re.compile(r"[a-zàéèêëìíîïòóôõöùúûüñçăěĕîôû']+", re.I)
MIN_LEN = 3
LIMIT = 40000

# target lexicon, real target corpus, nearest confusable, third-language screen.
# Identical to phase60's LANGS so cached weights reproduce its published numbers.
#
# `screen` is a LIST as of 2026-09-02. It was a single corpus, and for
# Cirebonese that left Sundanese unscreened: the highest-scoring item in the
# MCQA translation pilot scored +2.675 -- more than double the real-corpus
# anchor of +1.212 -- and was Sundanese, not Cirebonese ("upami", "manehna",
# "nu"). With nothing in the contrast to penalise Sundanese vocabulary, the
# scorer rated it as strongly-target (F35).
#
# This is not a corner case for this language pair. Cirebon sits on the
# Javanese-Sundanese border, the LID accept-list was widened to admit sun_Latn
# on 2026-08-19, and the generators demonstrably drift to Sundanese. Screening
# only Javanese and Indonesian left the single most likely confusable out.
LANGS = {
    "cirebonese": {
        "lexicon": "cbn_idn.json",
        # 2026-09-03: dataset/eval/cbn/ood_clean was REMOVED from the target.
        # F52 showed it is 23% Cirebonese -- mostly Indonesian prose and poetry
        # -- so the scorer was learning Indonesian document frequencies as
        # "Cirebonese". That biases the score UPWARD for Indonesian-like text,
        # i.e. toward accepting contamination, which is the dangerous direction.
        # cbn_train_disjoint is the 100%-pure training half of the split built
        # by build_cbn_eval_floor (F56) and is disjoint from the new eval floor,
        # so weights are no longer fitted on anything the scorer is judged on.
        "target": [ROOT / "dataset/cpt/cbn_train_disjoint"],
        "contaminant": ROOT / "dataset/cpt/jav_clean_v3",
        "screen": [ROOT / "dataset/cpt/id_valid_hq_5000",
                   ROOT / "dataset/cpt/sun_wiki_raw",
                   # colloquial/social Indonesian. The formal screen above does
                   # NOT catch it, so Jakarta slang scored +0.439 -- above the
                   # best generator's median -- and a model writing slang ranked
                   # as writing Cirebonese (F38).
                   ROOT / "dataset/cpt/id_informal_screen"],
    },
    "balinese": {
        "lexicon": "bali_idn.json",
        "target": [ROOT / "dataset/cpt/ban_clean_v6_train"],
        "contaminant": ROOT / "dataset/cpt/id_valid_hq_5000",
        "screen": [ROOT / "dataset/cpt/jav_clean_v3",
                   ROOT / "dataset/cpt/sun_wiki_raw"],
    },
}

# Bump when LANGS changes. Any stored s_disc number carries the version it was
# computed under; mixing versions in one table silently reorders it (F36).
SCORER_VERSION = "2026-09-03-clean-cbn-target"

_WEIGHTS: dict[str, dict[str, float]] = {}


def tokens(t):
    return WORD.findall((t or "").lower())


def _read_texts(paths, limit=LIMIT):
    from datasets import load_from_disk
    out = []
    for p in ([paths] if isinstance(paths, Path) else paths):
        d = load_from_disk(str(p))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        col = next((c for c in ("text", "cirebonese", "balinese", "javanese", "content")
                    if c in d.column_names), d.column_names[0])
        out.extend(d.select(range(min(limit, len(d))))[col])
    return out


def _doc_freq(texts):
    df = collections.Counter()
    for t in texts:
        for w in set(tokens(t)):
            df[w] += 1
    return df, len(texts)


def build_weights(lang, force=False):
    """Build (and cache) the per-entry log-odds weights for one language."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{lang}.json"
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))

    cfg = LANGS[lang]
    lex = {k.lower() for k in json.loads((DICT / cfg["lexicon"]).read_text(encoding="utf-8"))}
    dft, nt = _doc_freq(_read_texts(cfg["target"]))
    dfc, nc = _doc_freq(_read_texts(cfg["contaminant"]))
    screens = cfg["screen"]
    if isinstance(screens, Path):
        screens = [screens]
    screen_df = [_doc_freq(_read_texts(s)) for s in screens]

    w = {}
    for k in lex:
        rt = (dft.get(k, 0) + 0.5) / (nt + 1)
        rivals = [(dfc.get(k, 0) + 0.5) / (nc + 1)]
        rivals += [(df.get(k, 0) + 0.5) / (n + 1) for df, n in screen_df]
        # contrast against the STRONGEST rival, not the sum: a word common in
        # any one confusable language must not count as evidence for the target
        w[k] = math.log(rt / max(rivals))
    path.write_text(json.dumps(w, ensure_ascii=False), encoding="utf-8")
    return w


def get_weights(lang):
    if lang not in _WEIGHTS:
        _WEIGHTS[lang] = build_weights(lang)
    return _WEIGHTS[lang]


def s_disc_score(text, lang):
    """Mean log-odds over the document's in-lexicon tokens. 0.0 if no hits."""
    w = get_weights(lang)
    toks = {x for x in tokens(text) if len(x) >= MIN_LEN}
    hits = [w[x] for x in toks if x in w]
    return sum(hits) / len(hits) if hits else 0.0


def passes(text, lang, threshold=0.0):
    return s_disc_score(text, lang) >= threshold


# Real-corpus anchors, for reading a score against something. RE-MEASURED
# 2026-09-02 over 400 stride-sampled docs per corpus, under the Sundanese-screen
# weights. The phase60 values (cbn +1.2119 / ban +3.1946) belong to the previous
# SCORER_VERSION and must not be mixed with scores computed now.
# 2026-09-03: Cirebonese anchors RE-MEASURED after the contaminated eval set was
# removed from the scorer's target corpus. real_target is now measured on the
# HELD-OUT eval floor (ood_clean_v2), not on the corpus the weights were fitted
# to; the weight corpus itself scores +1.6053, only 0.11 above, so the scorer
# generalises rather than memorises.
# The Indonesian anchor moved -0.4554 -> -1.7122. That 1.26 shift IS the old
# contamination: Indonesian text sat inside the target corpus, so the old scorer
# rated Indonesian far too generously. Every cbn score under the previous
# SCORER_VERSION was biased toward accepting Indonesian.
ANCHORS = {
    "cirebonese": {"real_target": 1.4956, "real_javanese": -0.1445,
                   "real_indonesian": -1.7122, "real_sundanese": -2.1667,
                   # residual gap: Balinese is NOT screened for this scorer,
                   # so do not use it to separate cbn from ban
                   "real_balinese": 0.4460},
    "balinese": {"real_target": 2.5316, "real_indonesian": -2.3586,
                 "real_javanese": -2.4041, "real_sundanese": -2.5351,
                 "real_cirebonese": -1.1160},
}


if __name__ == "__main__":
    import sys
    for lang in (sys.argv[1:] or list(LANGS)):
        w = build_weights(lang, force="--force" in sys.argv)
        print(f"{lang}: {len(w)} weighted entries -> {CACHE / (lang + '.json')}")
        print(f"  anchors: {ANCHORS[lang]}")
