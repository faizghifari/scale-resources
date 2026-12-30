"""Phase 03a: build a BLiMP-style minimal-pair eval set for Balinese by
rule-based perturbation of real held-out sentences.

CAUTION -- READ BEFORE TRUSTING ANY NUMBER FROM THIS SET
----------------------------------------------------------
Every pair in this dataset is AUTOMATICALLY GENERATED and UNVALIDATED by a
native speaker. The perturbation rules encode a simplified, textbook picture
of Balinese morphosyntax; real Balinese has dialectal variation, register
variation (low/middle/high speech levels), and morphophonemic processes this
script does not model (e.g. the N- nasal prefix's ng-/ny-/n-/m- allomorphy is
not attempted here at all -- see WEAK SPOTS below). Some fraction of the
"bad" sentences this script produces are, despite the intent, still
acceptable Balinese to a native ear. Any accuracy number computed by scoring
a language model against this set (P(good) > P(bad)) is therefore CEILINGED
by that fraction, not by 100%. `figures/phase03a_validation_sample.tsv` is
exactly the artifact needed to measure that ceiling: 300 pairs sampled evenly
across the five phenomena, with a blank `is_bad_really_ungrammatical` column
for a native speaker to fill in. Until that sample comes back, treat this set
as a plausible-but-unaudited proxy, not ground truth.

WHY RULE-BASED PERTURBATION, NOT MultiBLiMP
---------------------------------------------
The standard automatic recipe for BLiMP-style minimal pairs (MultiBLiMP)
needs two things Balinese does not have: a Universal Dependencies treebank to
locate subject-verb agreement, and subject-verb agreement itself to violate.
No UD treebank for Balinese exists, and Balinese is an isolating,
head-initial SVO language with no verb agreement morphology to corrupt --
verbs do not inflect for the subject's person/number the way e.g. Indonesian
or English do (Balinese verbal affixes mark voice/valency, not agreement).
So instead of finding and violating agreement, this script violates five
other things that ARE real, checkable structural facts about Balinese: (1)
the affix inventory and its slot structure, (2) the definite/possessive
enclitic system, (3) the closed class of function words and their syntactic
categories, (4) SVO word order, and (5) strict head-initial PP order
(prepositions precede their complement; a clause-final stranded preposition
is a word-order violation, unlike e.g. English "who did you talk to").

WHAT THIS BUILDS
-----------------
Sentences (not whole documents) are extracted from a held-out real-Balinese
corpus (default dataset/cpt/ban_clean_v3_val, built by
phase02g_clean_corpora_v3.py). This is the THIRD source this script has
pointed at, each replacing one found to be contaminated:

    bali_valid_hq_5000    ~44% contaminated: ~25% English/German e-commerce
                           keyword spam (the "ring" homograph -- it is a
                           high-frequency Balinese preposition AND a jewelry
                           word), the rest below the lexicon floor.
    bali_real_clean_val   (phase02b) fixed the English/German spam but
                           missed a raw-scrape literal-backslash-n artifact
                           and, as the first run of THIS script surfaced by
                           spot-check, still admitted non-English
                           contamination invisible to an English/German
                           marker list: Indonesian/Malay forum chat in
                           Kaskus register (ane/agan/ente), Indonesian
                           hardware and property listings, and Malay text --
                           all clearing the Balinese lexicon floor on shared
                           Austronesian vocabulary and homographs of their
                           own ("ring" is also Indonesian "ringan"/a ring
                           spanner; "sane" is also Malay "there").
    ban_clean_v3_val       (phase02g) adds a GlotLID language-ID gate and an
                           Indonesian-dominance lexicon filter, and repairs
                           the backslash-n artifact at source instead of
                           filtering around it. Cut the deduped real-Balinese
                           pool from 201,399 to 95,477 docs -- more than half
                           of what looked like clean Balinese was not.

Sentences with >=8 words and >=60 chars are kept as perturbation candidates
-- short enough fragments give too few opportunities for any rule to fire,
and are noisy to score anyway.

DEFENSIVE SOURCE-QUALITY GUARD
-------------------------------
Because an upstream filter has now been wrong THREE times in a row
(bali_valid_hq_5000, then bali_real_clean_val, and ban_clean_v3_val is only
as good as its own untested GlotLID gate), this script does not simply trust
whatever --source claims to already be clean. Every sentence that passes the
length filter is additionally checked, independently, against four guards
before it may become a `good` candidate:

    en_de_marker_frac    >=30% of its tokens are in EN_MARKERS (imported
                          directly from phase02e_rebuild_clean_corpora.py --
                          the same list used to build the v2 "clean" source,
                          kept as a belt-and-suspenders re-check)
    repetition_spam      >=20 words AND its single most frequent token
                          accounts for >=25% of all tokens (phase02e's
                          length-conditioned repetition filter, re-derived
                          here rather than assumed inherited)
    literal_backslash_n  contains the literal two-character sequence "\\n"
                          (the raw-scrape artifact found by inspection of
                          the first run's output; phase02g now repairs this
                          at source, so this guard is expected to reject
                          ~0 candidates against ban_clean_v3_val -- it stays
                          in as cheap insurance against a future regression,
                          and the run report says explicitly whether it
                          found zero, rather than leaving that ambiguous)
    indonesian_dominant  Indonesian-lexicon coverage exceeds Balinese-
                          lexicon coverage by >=0.20 (same scoring phase02g
                          uses: fraction of unique tokens, len>=3, that are
                          lexicon keys). THIS is the guard that catches the
                          Kaskus-register/Indonesian-listing contamination
                          this script's own first run surfaced -- an
                          English/German marker list cannot see it, and it
                          is exactly the source-quality gap the v2 -> v3
                          rebuild closed upstream. Kept here too, again as
                          insurance rather than blind trust.

Each guard's rejection count is tracked independently and reported, so a
large rejection fraction is visible rather than silently absorbed.

Each of five rule functions below takes one candidate sentence and, if
applicable, returns a single one-word (or one-adjacent-pair) edit that
should make the sentence ill-formed:

    affix_substitution           swap a prefix/suffix for a different one
                                  from the same slot (ma-/ka-/pa- prefixes;
                                  -ang/-in/-an suffixes)
    clitic_misuse                swap enclitic -e <-> -ne, or double an
                                  already-cliticized word (illegal stacking)
    function_word_substitution   replace a function word with one from a
                                  DIFFERENT explicit syntactic class (e.g.
                                  preposition -> conjunction), never within
                                  the same class (a same-class swap is often
                                  still grammatical, just a different
                                  meaning -- that would not test anything)
    word_order_swap              swap two adjacent content words (SVO
                                  violation), never touching the sentence's
                                  first word
    preposition_stranding        move a preposition from mid-sentence to the
                                  clause-final position, illegal because
                                  Balinese PPs are strictly head-initial

The target is 1000 pairs per phenomenon. If a phenomenon's rule cannot find
that many applicable sentences in the source pool, this script emits as many
as it legitimately can and records the shortfall in the JSON report --
padding by repeating pairs would silently corrupt the eval set's item
independence, so it is refused outright.

WEAK SPOTS -- specific, known ways a "bad" sentence may not actually be bad
------------------------------------------------------------------------------
- affix_substitution: pa- and ka- are genuinely productive across several
  semantically distinct nominalization/causative patterns, and some
  substituted forms (e.g. ka-stem <-> pa-stem) coincide with a real,
  independently attested Balinese word. This script does not check the
  output against a lexicon, so a small fraction of "bad" affix swaps are
  real words. The a- prefix and the N- nasal prefix (ng-/ny-/n-/m-
  allomorphy conditioned by the stem's initial phoneme) are deliberately
  EXCLUDED from detection: matching them reliably from surface form alone
  would require phonological analysis this script does not do, and a wrong
  guess there is a false "ungrammatical" waiting to happen.
- clitic_misuse: -e and -ne are conditioned by whether the host word ends in
  a consonant or vowel (roughly: -e after consonant-final words, -ne after
  vowel-final words), so a naive swap sometimes produces exactly the form
  that would have been correct anyway on a different lexical item, or an
  output that is dialectally accepted in colloquial low-register Balinese.
- function_word_substitution: the class groupings (preposition,
  conjunction, relativizer, demonstrative, negator, aspect/modal,
  conditional/causal, additive/restrictive, existential) are a coarse,
  hand-built approximation. "sane" (relativizer) and "sané" spelling
  variants, or words that are genuinely ambiguous between two of these
  classes in running text, can make a cross-class swap look less deviant
  than intended.
- word_order_swap: this only swaps two ADJACENT content words. In a
  language with fairly free adjunct placement, some adjacent-word swaps
  (e.g. two coordinated nouns, or a noun and a following appositive) are
  still grammatical -- content-word adjacency is a proxy for "argument
  order," not a guarantee of it.
- preposition_stranding: robust for canonical PP-final movement, but if the
  moved preposition happened to already be sentence-final in a subordinate
  clause reading, or the sentence has quoted/parenthetical material near the
  end, the resulting string can read as merely awkward rather than clearly
  ungrammatical.

None of this is fixed by more code inside this script -- it is exactly what
the native-speaker TSV sample is for.

Writes: dataset/eval/ban_minimal_pairs
        autoresearch/experiments/results/phase03a_minimal_pairs.json
        autoresearch/experiments/figures/phase03a_validation_sample.tsv
"""
import argparse
import csv
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from datasets import Dataset, load_from_disk

ROOT = Path("/home/haznitrama/scale-resources")

sys.path.insert(0, str(ROOT / "autoresearch/experiments"))
# EN_MARKERS and tokenize are imported (not copied) from
# phase02e_rebuild_clean_corpora.py -- the same English/German marker list
# and bag-of-words tokenizer that built the v2 "clean" source, reused here as
# an independent re-check rather than a second, drifting copy.
from phase02e_rebuild_clean_corpora import EN_MARKERS, tokenize  # noqa: E402

sys.path.insert(0, str(ROOT / "autoresearch/exp"))
# target_lexicon / idn_to_target imported the same way phase02g_clean_corpora_v3.py
# does, so the Indonesian-dominance guard below scores identically to the
# upstream filter it is double-checking.
from lexicon_utils import target_lexicon, idn_to_target  # noqa: E402

IND_LEX = set(idn_to_target("balinese")) | set(idn_to_target("cirebonese"))
BAN_LEX = set(target_lexicon("balinese"))

DEFAULT_SOURCE = "dataset/cpt/ban_clean_v6_val"
OUT_DATASET = ROOT / "dataset/eval/ban_minimal_pairs"
RESULTS = ROOT / "autoresearch/experiments/results/phase03a_minimal_pairs.json"
VALIDATION_TSV = ROOT / "autoresearch/experiments/figures/phase03a_validation_sample.tsv"

SEED = 42
MIN_WORDS = 8
MIN_CHARS = 60
TARGET_PER_PHENOMENON = 1000
VALIDATION_SAMPLE_SIZE = 300

# --- defensive source-quality guard thresholds (see module docstring) -----
EN_MARKER_FRAC_MAX = 0.30
REPEAT_MIN_WORDS = 20
REPEAT_MAX_SHARE = 0.25
LITERAL_BACKSLASH_N = "\\n"      # two literal chars: backslash then 'n'
IND_DOMINANT_DELTA = 0.20        # Indonesian-lexicon coverage - Balinese >= this
GUARD_LOUD_WARN_FRACTION = 0.05  # print a loud warning above this reject rate

# --- source-readiness polling (the source may still be being written) -----
SOURCE_POLL_S = 30
SOURCE_MAX_WAIT_S = 3600

WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")

# ---------------------------------------------------------------------------
# Balinese-specific morphosyntax tables (see module docstring for rationale)
# ---------------------------------------------------------------------------

AFFIX_PREFIXES = ["ma", "ka", "pa"]           # detected prefix slot class
AFFIX_SUFFIXES = ["ang", "in", "an"]          # detected suffix slot class

FUNCTION_WORD_CLASSES = {
    "preposition": ["ring", "ka", "saking", "antuk", "olih"],
    "conjunction": ["miwah", "utawi"],
    "relativizer": ["sane"],
    "demonstrative": ["punika", "nika", "puniki", "niki"],
    "negator": ["nenten", "durung"],
    "aspect_modal": ["sampun", "dados", "mangda"],
    "conditional_causal": ["yening", "duaning"],
    "additive_restrictive": ["taler", "wantah"],
    "existential": ["wenten"],
}
WORD_TO_CLASS = {w: c for c, ws in FUNCTION_WORD_CLASSES.items() for w in ws}
ALL_FUNCTION_WORDS = set(WORD_TO_CLASS)

PREPOSITIONS_STRAND = ["ring", "ka", "saking", "antuk", "olih"]


def get_words(sentence):
    """Return [(start, end, surface_word), ...] spans over `sentence`."""
    return [(m.start(), m.end(), m.group()) for m in WORD_RE.finditer(sentence)]


def _cap_like(model_word, new_word):
    if model_word[:1].isupper():
        return new_word[:1].upper() + new_word[1:]
    return new_word


# ---------------------------------------------------------------------------
# Perturbation rules. Each takes (sentence, rng) and returns either None (no
# applicable edit found) or (bad_sentence, edit_description).
# ---------------------------------------------------------------------------

def affix_substitution(sentence, rng):
    words = get_words(sentence)
    candidates = []
    for idx, (s, e, w) in enumerate(words):
        wl = w.lower()
        for pre in AFFIX_PREFIXES:
            if wl.startswith(pre) and (len(w) - len(pre)) >= 3:
                candidates.append((idx, "prefix", pre))
        for suf in AFFIX_SUFFIXES:
            if wl.endswith(suf) and (len(w) - len(suf)) >= 3:
                candidates.append((idx, "suffix", suf))
    if not candidates:
        return None
    rng.shuffle(candidates)
    for idx, kind, affix in candidates:
        s, e, w = words[idx]
        if kind == "prefix":
            stem = w[len(affix):]
            options = [p for p in AFFIX_PREFIXES if p != affix]
            new_affix = rng.choice(options)
            new_word = _cap_like(w, new_affix + stem)
        else:
            stem = w[: -len(affix)]
            options = [su for su in AFFIX_SUFFIXES if su != affix]
            new_affix = rng.choice(options)
            new_word = stem + new_affix
        if new_word.lower() == w.lower():
            continue
        bad = sentence[:s] + new_word + sentence[e:]
        if bad == sentence:
            continue
        desc = f"{kind} affix substitution: '{w}' -> '{new_word}' ({affix}- -> {new_affix}- slot)"
        return bad, desc
    return None


def clitic_misuse(sentence, rng):
    words = get_words(sentence)
    candidates = []
    for idx, (s, e, w) in enumerate(words):
        wl = w.lower()
        if len(w) < 4:
            continue
        if wl.endswith("ne"):
            candidates.append((idx, "swap_ne_to_e"))
            candidates.append((idx, "double_clitic"))
        elif wl.endswith("e"):
            candidates.append((idx, "swap_e_to_ne"))
    if not candidates:
        return None
    rng.shuffle(candidates)
    for idx, kind in candidates:
        s, e, w = words[idx]
        if kind == "swap_e_to_ne":
            new_word = w[:-1] + "ne"
            desc = f"clitic misuse: -e -> -ne on '{w}' -> '{new_word}'"
        elif kind == "swap_ne_to_e":
            new_word = w[:-2] + "e"
            desc = f"clitic misuse: -ne -> -e on '{w}' -> '{new_word}'"
        else:
            new_word = w + "ne"
            desc = f"clitic misuse: illegal double clitic '{w}' -> '{new_word}'"
        if new_word.lower() == w.lower():
            continue
        bad = sentence[:s] + new_word + sentence[e:]
        if bad == sentence:
            continue
        return bad, desc
    return None


def function_word_substitution(sentence, rng):
    words = get_words(sentence)
    candidates = [idx for idx, (s, e, w) in enumerate(words) if w.lower() in WORD_TO_CLASS]
    if not candidates:
        return None
    rng.shuffle(candidates)
    for idx in candidates:
        s, e, w = words[idx]
        wl = w.lower()
        own_class = WORD_TO_CLASS[wl]
        other_classes = [c for c in FUNCTION_WORD_CLASSES if c != own_class]
        rng.shuffle(other_classes)
        for new_class in other_classes:
            new_word_lower = rng.choice(FUNCTION_WORD_CLASSES[new_class])
            if new_word_lower == wl:
                continue
            new_word = _cap_like(w, new_word_lower)
            bad = sentence[:s] + new_word + sentence[e:]
            if bad == sentence:
                continue
            desc = (f"function word substitution across classes: '{w}' "
                     f"({own_class}) -> '{new_word}' ({new_class})")
            return bad, desc
    return None


def word_order_swap(sentence, rng):
    words = get_words(sentence)
    candidates = []
    for i in range(1, len(words) - 1):
        s1, e1, w1 = words[i]
        s2, e2, w2 = words[i + 1]
        if (len(w1) >= 4 and len(w2) >= 4
                and w1.lower() not in ALL_FUNCTION_WORDS
                and w2.lower() not in ALL_FUNCTION_WORDS):
            candidates.append(i)
    if not candidates:
        return None
    rng.shuffle(candidates)
    for i in candidates:
        s1, e1, w1 = words[i]
        s2, e2, w2 = words[i + 1]
        if w1.lower() == w2.lower():
            continue
        between = sentence[e1:s2]
        bad = sentence[:s1] + w2 + between + w1 + sentence[e2:]
        if bad == sentence:
            continue
        desc = f"word order swap: '{w1} {w2}' -> '{w2} {w1}'"
        return bad, desc
    return None


def preposition_stranding(sentence, rng):
    m = re.search(r"([.!?,;:]+)\s*$", sentence)
    if m:
        trail = m.group(1)
        body = sentence[: m.start()]
    else:
        trail = ""
        body = sentence
    words = get_words(body)
    candidates = [i for i, (s, e, w) in enumerate(words) if w.lower() in PREPOSITIONS_STRAND]
    if not candidates:
        return None
    rng.shuffle(candidates)
    for idx in candidates:
        if idx == len(words) - 1:
            continue  # already sentence-final; stranding it is a no-op
        s, e, w = words[idx]
        before = body[:s]
        after = body[e:]
        if before.endswith(" ") and after.startswith(" "):
            after = after[1:]
        new_body = (before + after).rstrip()
        w_moved = w
        if idx == 0:
            w_moved = w[:1].lower() + w[1:] if w[:1].isupper() else w
            nb_stripped = new_body.lstrip()
            if nb_stripped:
                lead_ws = new_body[: len(new_body) - len(nb_stripped)]
                new_body = lead_ws + nb_stripped[:1].upper() + nb_stripped[1:]
        bad = new_body + " " + w_moved + trail
        if bad.strip() == sentence.strip():
            continue
        desc = f"preposition stranding: moved '{w}' from mid-sentence to clause-final position"
        return bad, desc
    return None


PHENOMENA = {
    "affix_substitution": affix_substitution,
    "clitic_misuse": clitic_misuse,
    "function_word_substitution": function_word_substitution,
    "word_order_swap": word_order_swap,
    "preposition_stranding": preposition_stranding,
}

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def lex_score(text, lex):
    """Fraction of unique tokens (len>=3) that are keys in `lex`. Identical
    scoring to phase02g_clean_corpora_v3.py's own lex_score, so the
    indonesian_dominant guard below double-checks on the same yardstick."""
    toks = [t for t in set(tokenize(text)) if len(t) >= 3]
    if not toks:
        return 0.0
    return sum(1 for t in toks if t in lex) / len(toks)


def evaluate_guards(sentence):
    """Independently evaluate each source-quality guard against `sentence`.
    Returns {guard_name: bool_tripped}. Independent (not short-circuited) so
    per-guard rejection counts are meaningful even when a sentence trips
    more than one at once."""
    words = [w.lower() for w in tokenize(sentence)]
    n = len(words) or 1
    en_frac = sum(1 for w in words if w in EN_MARKERS) / n
    cnt = Counter(words)
    top_share = (cnt.most_common(1)[0][1] / n) if cnt else 0.0
    ind_delta = lex_score(sentence, IND_LEX) - lex_score(sentence, BAN_LEX)
    return {
        "literal_backslash_n": LITERAL_BACKSLASH_N in sentence,
        "en_de_marker_frac": en_frac >= EN_MARKER_FRAC_MAX,
        "repetition_spam": n >= REPEAT_MIN_WORDS and top_share >= REPEAT_MAX_SHARE,
        "indonesian_dominant": ind_delta >= IND_DOMINANT_DELTA,
    }


def extract_sentences(dataset):
    """Flatten dataset['text'] into (doc_index, sentence) candidates that
    pass the length filter AND the defensive source-quality guard (see
    module docstring). Returns (candidates, guard_report)."""
    out = []
    seen = set()
    guard_trip_counts = Counter()
    guard_considered = 0
    guard_rejected = 0
    for doc_idx, text in enumerate(dataset["text"]):
        for para in text.split("\n"):
            para = para.strip()
            if not para:
                continue
            for sent in SENT_SPLIT_RE.split(para):
                sent = sent.strip()
                if len(sent) < MIN_CHARS:
                    continue
                if len(sent.split()) < MIN_WORDS:
                    continue
                if sent in seen:
                    continue
                seen.add(sent)
                guard_considered += 1
                flags = evaluate_guards(sent)
                if any(flags.values()):
                    guard_rejected += 1
                    for name, tripped in flags.items():
                        if tripped:
                            guard_trip_counts[name] += 1
                    continue
                out.append((doc_idx, sent))
    guard_report = {
        "considered": guard_considered,
        "rejected_total": guard_rejected,
        "rejected_fraction": round(guard_rejected / guard_considered, 4) if guard_considered else 0.0,
        "rejected_by_guard": dict(guard_trip_counts),
        "kept": len(out),
    }
    return out, guard_report


def build_phenomenon(name, fn, sentences, seed_offset):
    rng = random.Random(SEED + seed_offset)
    order = list(range(len(sentences)))
    rng.shuffle(order)
    pairs = []
    used_goods = set()
    for idx in order:
        if len(pairs) >= TARGET_PER_PHENOMENON:
            break
        doc_idx, sent = sentences[idx]
        if sent in used_goods:
            continue
        result = fn(sent, rng)
        if result is None:
            continue
        bad, desc = result
        if bad == sent:
            continue
        used_goods.add(sent)
        pairs.append({
            "phenomenon": name,
            "good": sent,
            "bad": bad,
            "edit_description": desc,
            "source_index": doc_idx,
        })
    return pairs


def wait_for_source(source_abs, poll_s=SOURCE_POLL_S, max_wait_s=SOURCE_MAX_WAIT_S):
    """Poll for `source_abs` (an HF save_to_disk directory) to appear rather
    than falling back to an older, already-superseded source. Returns the
    number of seconds waited."""
    marker = Path(source_abs) / "dataset_info.json"
    waited = 0
    if marker.exists():
        return 0
    print(f"source not ready yet: {source_abs} -- polling every {poll_s}s "
          f"(refusing to fall back to an older --source)", flush=True)
    while not marker.exists():
        if waited >= max_wait_s:
            raise TimeoutError(
                f"source {source_abs} did not appear after {max_wait_s}s -- giving up "
                f"rather than silently using a different/older source")
        time.sleep(poll_s)
        waited += poll_s
        print(f"  ... still waiting on {source_abs} ({waited}s elapsed)", flush=True)
    print(f"source appeared after {waited}s wait", flush=True)
    return waited


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=str, default=DEFAULT_SOURCE,
                     help="HF dataset (save_to_disk format) with a 'text' column")
    args = ap.parse_args()

    t0 = time.time()
    source_path = args.source
    source_abs = source_path if Path(source_path).is_absolute() else str(ROOT / source_path)

    waited_s = wait_for_source(source_abs)

    print(f"=== loading source: {source_abs} ===", flush=True)
    ds = load_from_disk(source_abs)
    n_docs = len(ds)
    print(f"loaded {n_docs:,} documents", flush=True)

    sentences, guard_report = extract_sentences(ds)
    print(f"length-filtered+deduped candidates considered by guard: "
          f"{guard_report['considered']:,}", flush=True)
    print(f"guard rejected {guard_report['rejected_total']:,} "
          f"({guard_report['rejected_fraction']:.1%}) by reason: "
          f"{guard_report['rejected_by_guard']}", flush=True)
    bs_n_rejects = guard_report["rejected_by_guard"].get("literal_backslash_n", 0)
    if bs_n_rejects == 0:
        print("literal_backslash_n guard rejected 0 candidates -- consistent with "
              "phase02g repairing that scrape artifact at source; guard kept anyway "
              "as insurance against a future regression.", flush=True)
    else:
        print(f"literal_backslash_n guard still rejected {bs_n_rejects:,} candidates "
              f"despite the v3 source -- NOT fully repaired upstream.", flush=True)
    if guard_report["rejected_fraction"] >= GUARD_LOUD_WARN_FRACTION:
        print("", flush=True)
        print("!" * 70, flush=True)
        print(f"! WARNING: source-quality guard rejected "
              f"{guard_report['rejected_fraction']:.1%} of candidates -- "
              f"that is a large fraction. The --source dataset may still be "
              f"contaminated; do not assume it is clean just because it is "
              f"the current default.", flush=True)
        print("!" * 70, flush=True)
        print("", flush=True)
    print(f"extracted {len(sentences):,} candidate sentences "
          f"(>= {MIN_WORDS} words, >= {MIN_CHARS} chars, deduped, guard-passed)", flush=True)

    all_pairs = []
    per_phenom_report = {}
    for offset, (name, fn) in enumerate(PHENOMENA.items()):
        print(f"=== phenomenon: {name} ===", flush=True)
        pairs = build_phenomenon(name, fn, sentences, seed_offset=offset * 1009)
        achieved = len(pairs)
        shortfall = max(0, TARGET_PER_PHENOMENON - achieved)
        print(f"{name}: achieved {achieved:,} / requested {TARGET_PER_PHENOMENON:,} "
              f"(shortfall {shortfall:,})", flush=True)
        all_pairs.extend(pairs)
        per_phenom_report[name] = {
            "requested": TARGET_PER_PHENOMENON,
            "achieved": achieved,
            "shortfall": shortfall,
            "examples": pairs[:3],
        }

    print(f"=== total pairs: {len(all_pairs):,} ===", flush=True)

    OUT_DATASET.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(all_pairs).save_to_disk(str(OUT_DATASET))
    print(f"saved dataset -> {OUT_DATASET}", flush=True)

    # --- native-speaker validation sample -------------------------------
    per_phenom_sample_n = VALIDATION_SAMPLE_SIZE // len(PHENOMENA)
    val_rng = random.Random(SEED + 999)
    by_phenom = defaultdict(list)
    for p in all_pairs:
        by_phenom[p["phenomenon"]].append(p)

    validation_rows = []
    for name in PHENOMENA:
        pool = by_phenom[name]
        k = min(per_phenom_sample_n, len(pool))
        validation_rows.extend(val_rng.sample(pool, k))

    VALIDATION_TSV.parent.mkdir(parents=True, exist_ok=True)
    with open(VALIDATION_TSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["phenomenon", "good", "bad", "edit_description",
                     "is_bad_really_ungrammatical"])
        for row in validation_rows:
            w.writerow([row["phenomenon"], row["good"], row["bad"],
                        row["edit_description"], ""])
    print(f"wrote validation sample ({len(validation_rows):,} rows) -> {VALIDATION_TSV}", flush=True)

    # --- report -----------------------------------------------------------
    out = {
        "exp": "phase03a_minimal_pairs",
        "created": datetime.now(timezone.utc).isoformat(),
        "motivation": (
            "MultiBLiMP-style automatic minimal pairs require a UD treebank and "
            "subject-verb agreement to violate; Balinese has neither (no UD "
            "treebank, isolating language, no verb agreement). Instead these "
            "pairs perturb real held-out Balinese sentences via five rule-based "
            "morphosyntactic violations. UNVALIDATED by native speakers -- see "
            "the validation TSV and module docstring for the honest caveats."
        ),
        "seed": SEED,
        "source": source_abs,
        "source_wait_s": waited_s,
        "filters": {"min_words": MIN_WORDS, "min_chars": MIN_CHARS},
        "source_quality_guard": {
            "purpose": (
                "Defensive re-check applied inside this script regardless of "
                "what the --source dataset claims to already have filtered -- "
                "an upstream filter has been wrong three times running (see "
                "module docstring): bali_valid_hq_5000, then "
                "bali_real_clean_val, then (pending this guard) ban_clean_v3_val."
            ),
            "thresholds": {
                "en_de_marker_frac_max": EN_MARKER_FRAC_MAX,
                "repetition_min_words": REPEAT_MIN_WORDS,
                "repetition_max_top_token_share": REPEAT_MAX_SHARE,
                "literal_backslash_n_sequence": True,
                "indonesian_dominant_delta": IND_DOMINANT_DELTA,
            },
            "literal_backslash_n_rejects": bs_n_rejects,
            "literal_backslash_n_note": (
                "0 rejects -- consistent with phase02g repairing this scrape "
                "artifact upstream; guard kept as insurance." if bs_n_rejects == 0
                else f"{bs_n_rejects} rejects -- NOT fully repaired upstream despite v3 source."
            ),
            **guard_report,
        },
        "doc_counts": {
            "source_documents": n_docs,
            "candidate_sentences": len(sentences),
        },
        "target_per_phenomenon": TARGET_PER_PHENOMENON,
        "total_pairs": len(all_pairs),
        "phenomena": per_phenom_report,
        "output_dataset": str(OUT_DATASET),
        "validation_sample": {
            "path": str(VALIDATION_TSV),
            "requested_size": VALIDATION_SAMPLE_SIZE,
            "actual_size": len(validation_rows),
            "purpose": (
                "Sampled evenly across phenomena for a native speaker to mark "
                "whether the 'bad' sentence is genuinely ungrammatical. The "
                "resulting fraction is the validity ceiling on any accuracy "
                "computed from this eval set -- NOT a build prerequisite, this "
                "set is usable before that review comes back, just unaudited."
            ),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(__import__("json").dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote report -> {RESULTS}", flush=True)

    # --- summary table ------------------------------------------------------
    print("", flush=True)
    print(f"{'phenomenon':<30} {'achieved':>10} {'requested':>10} {'shortfall':>10}", flush=True)
    print("-" * 62, flush=True)
    for name, rep in per_phenom_report.items():
        print(f"{name:<30} {rep['achieved']:>10,} {rep['requested']:>10,} {rep['shortfall']:>10,}", flush=True)
    print("-" * 62, flush=True)
    print(f"{'TOTAL':<30} {len(all_pairs):>10,}", flush=True)
    print("", flush=True)
    print("PHASE03A COMPLETE", flush=True)


if __name__ == "__main__":
    main()
