"""Phase 03b: build HARDER, structurally deeper minimal pairs for Balinese --
the phase03a set, but immune to word frequency by construction.

WHY THIS SCRIPT EXISTS
-----------------------
phase03a_build_minimal_pairs.py built 5 phenomena x 1000 pairs and they were
just validated against a unigram (bag-of-words, zero structural knowledge)
baseline fitted on the training corpus, scored with ties counted as 0.5:

    clitic_misuse                0.962   <- BROKEN: solvable without grammar
    affix_substitution           0.940   <- BROKEN
    function_word_substitution   0.791   <- largely broken
    preposition_stranding        0.500   <- clean
    word_order_swap              0.500   <- clean

The three broken phenomena SUBSTITUTE tokens: a word is deleted and a
different word (different affix, different clitic, different function-word
class) is inserted in its place. That changes WHICH WORDS are present in
`bad` vs `good`, so a model with literally no syntax -- just "which words
are frequent/plausible in this language" -- gets most of the signal for
free. Concretely: `bad` contains a token that never (or rarely) occurs in
the training corpus at that unigram frequency, so P(bad) < P(good) even
under a unigram model. That is not testing grammar; it's testing frequency.

The two clean phenomena (word_order_swap, preposition_stranding) are pure
PERMUTATIONS: they only reorder tokens that both already existed in `good`.
A unigram / bag-of-words model computes P(sentence) as (up to normalization)
a function of the sentence's token MULTISET alone, order-independent. Since
good and bad share an identical multiset, the model assigns them IDENTICAL
scores -- an exact tie, every time, by mathematical necessity, not by luck.
That's why those two phenomena land at exactly 0.500: the baseline literally
cannot do better than a coin flip, ties counted as 0.5.

But those two clean phenomena are now near CEILING against a real trained
model (0.973 and 0.995) -- they separate a real model from a garbage one,
but everything above "garbage" scores about the same, so they cannot RANK
several reasonable checkpoints against each other. That ranking task is
exactly what a follow-up scale-up experiment needs. Hence this script:
harder pure-permutation phenomena that keep the unigram-immunity guarantee
of the two clean phase03a phenomena, but are harder for an actual model
(longer-range dependencies, less locally recoverable) so there is headroom
between "garbage" and "good" for real trained checkpoints to spread out on.

THE HARD REQUIREMENT: UNIGRAM IMMUNITY BY CONSTRUCTION
---------------------------------------------------------
Every perturbation implemented below is a pure PERMUTATION of the
whitespace-separated tokens of the source sentence: `bad` is built by
reordering entries of `sentence.split()` and rejoining with a single space.
No token is ever added, deleted, or internally altered. This is what
guarantees, by construction and not by empirical luck, that a unigram
model -- which scores a sentence as a function of its token multiset,
order-blind -- cannot do better than an exact tie on any pair here. The
build step checks this invariant on every single emitted pair (skipping,
never silently "fixing", any violation) and a hard `assert` re-checks the
whole final dataset before it is written. The VALIDATION step at the end of
this script re-derives that guarantee empirically too: it fits a unigram
model on the training corpus and scores every pair this script just
produced. Every phenomenon MUST come out at 0.500 with (up to floating-point
summation noise) a 1.0 tie rate. If it doesn't, the permutation invariant
was violated somewhere and the phenomenon is not trustworthy -- this is
treated as a loud failure, not a warning.

THE FIVE HARD PHENOMENA (each a pure token permutation)
-----------------------------------------------------------
    swap_distant        swap two content words 3-6 token-positions apart
                         (phase03a's word_order_swap only did adjacent
                         (distance 1) swaps, which are the easiest possible
                         word-order violation to notice locally -- a bigram
                         model, let alone a real LM, sees the disagreement
                         immediately at one position. A distant swap forces
                         a model to track that a word landed in a locally
                         plausible-looking slot but is wrong relative to
                         something several tokens away.)
    span_reversal        reverse a contiguous 3-word span (not sentence-
                         initial). Locally, most adjacent pairs inside the
                         reversed span may still look plausible (Balinese
                         has fairly free adjunct order for many pairs); it
                         is the span's relationship to its OUTER context
                         that breaks.
    function_word_move   relocate one closed-class function word (from a
                         fixed 20-word list: prepositions, conjunctions,
                         relativizer, demonstratives, negators, aspect/
                         modal, conditional/causal, additive/restrictive,
                         existential) to a position >=2 slots away. Tests
                         whether a model has learned WHERE in the clause
                         each function word's syntactic slot is, not just
                         that it belongs somewhere in the sentence.
    verb_final           Balinese is SVO (head-initial, verb-medial); this
                         moves a verb-like token (detected by nasal/
                         derivational prefix ng-/ny-/n-/m-/ma-/ka- or by
                         suffix -ang/-in) to clause-final position, an OV
                         order Balinese does not license. This is the
                         phenomenon closest in spirit to phase03a's clean
                         word_order_swap but targets a specific grammatical
                         category (the verb) instead of an arbitrary
                         adjacent content-word pair.
    cyclic_rotate3       rotate 3 consecutive words (a b c -> c a b). A
                         3-cycle disturbs two adjacent-pair relationships at
                         once (a-b broken AND b-c broken, with a new c-a
                         adjacency formed) while still being a strictly
                         local edit -- a different difficulty profile from
                         span_reversal's a-c swap.

Each function only ever touches PURE alphabetic tokens (no attached
punctuation) for the token(s) it moves, and no phenomenon here moves or
relocates the sentence's LITERAL LAST token. This is a deliberate
simplification, not an oversight: many source sentences end with punctuation
glued onto the final whitespace token (e.g. "...kayuné."), and this script
works at the whitespace-token level (per the unigram-immunity requirement
above), not at the character-offset level phase03a used. If the final
token were eligible to move, a sentence-terminal period could end up
stranded mid-sentence purely as a side effect of tokenization, not because
of any word-order violation -- an accidental and misleading tell. Excluding
the final token index from every phenomenon (verb_final specifically MOVES
a verb TO that position, which is the point of that phenomenon) avoids this
confound at the cost of a small amount of position diversity.

SOURCE AND SOURCE-QUALITY GUARDS
-----------------------------------
Sentences come from --source (default dataset/cpt/ban_clean_v6_val, HF
save_to_disk format, column "text"), split into sentences the same way as
phase03a (paragraph split on "\\n", then sentence split on
[.!?]+whitespace). Only sentences with >=10 words and >=80 chars are kept as
candidates -- stricter than phase03a's 8/60 because the phenomena here need
more room (a 3-6 position swap needs at least 7 tokens just to exist, and
short sentences are noisier to score under a unigram model anyway).

Every candidate is independently re-checked (not trusted just because
--source claims to be clean already) against three guards, reusing the
EXACT SAME helpers phase03a used rather than re-deriving them:
    en_de_marker_frac    >=30% of tokens are in EN_MARKERS (imported from
                          phase02e_rebuild_clean_corpora.py)
    indonesian_dominant  Indonesian-lexicon coverage exceeds Balinese-
                          lexicon coverage by >=0.20 (fraction of unique
                          tokens, len>=3, that are lexicon keys -- imported
                          scoring logic via target_lexicon/idn_to_target
                          from lexicon_utils.py)
    literal_backslash_n  contains the literal two-character sequence "\\n"
See phase03a_build_minimal_pairs.py's module docstring for the full history
of why these three guards exist (three successive "clean" sources turned
out not to be). Each guard's rejection count is tracked and reported
independently.

TARGETS AND HONESTY ABOUT SHORTFALLS
----------------------------------------
1000 pairs requested per phenomenon. If a phenomenon's rule genuinely
cannot find that many applicable sentences in the guard-passed candidate
pool, this script emits as many as it legitimately can and records the
shortfall in the JSON report. It never pads with duplicates and never
loosens a guard or a structural constraint (e.g. the "don't touch the last
token" rule, or the "distance 3-6" window) to hit the number.

Writes: dataset/eval/ban_minimal_pairs_hard
        autoresearch/experiments/results/phase03b_hard_minimal_pairs.json
"""
import argparse
import math
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import Dataset, load_from_disk

ROOT = Path("/home/haznitrama/scale-resources")

sys.path.insert(0, str(ROOT / "autoresearch/experiments"))
# EN_MARKERS and tokenize are imported (not copied) from
# phase02e_rebuild_clean_corpora.py -- same list/tokenizer phase03a reused.
from phase02e_rebuild_clean_corpora import EN_MARKERS, tokenize  # noqa: E402

sys.path.insert(0, str(ROOT / "autoresearch/exp"))
# target_lexicon / idn_to_target imported the same way phase03a does, so the
# indonesian_dominant guard here scores identically to phase03a's guard and
# to the upstream phase02g filter it double-checks.
from lexicon_utils import target_lexicon, idn_to_target  # noqa: E402

IND_LEX = set(idn_to_target("balinese")) | set(idn_to_target("cirebonese"))
BAN_LEX = set(target_lexicon("balinese"))

DEFAULT_SOURCE = "dataset/cpt/ban_clean_v6_val"
TRAIN_SOURCE = ROOT / "dataset/cpt/ban_clean_v5_train"
OUT_DATASET = ROOT / "dataset/eval/ban_minimal_pairs_hard"
RESULTS = ROOT / "autoresearch/experiments/results/phase03b_hard_minimal_pairs.json"

SEED = 42
MIN_WORDS = 10
MIN_CHARS = 80
TARGET_PER_PHENOMENON = 1000

# --- defensive source-quality guard thresholds (see module docstring) -----
EN_MARKER_FRAC_MAX = 0.30
LITERAL_BACKSLASH_N = "\\n"      # two literal chars: backslash then 'n'
IND_DOMINANT_DELTA = 0.20        # Indonesian-lexicon coverage - Balinese >= this
GUARD_LOUD_WARN_FRACTION = 0.05  # print a loud warning above this reject rate

# --- unigram validation tolerance ------------------------------------------
UNIGRAM_EXPECTED = 0.500
UNIGRAM_TOLERANCE = 0.01

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# ---------------------------------------------------------------------------
# Token-level helpers. Everything below operates on sentence.split() -- pure
# whitespace tokens -- never on regex "word" spans, so that "swap/move/
# rotate tokens" is trivially and exactly a permutation of that token list.
# ---------------------------------------------------------------------------

CORE_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
PURE_TOKEN_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ]+$")


def is_pure_token(tok):
    """True if `tok` is a whitespace token consisting ONLY of letters -- no
    attached punctuation. Candidates for movement are restricted to pure
    tokens so that punctuation never gets relocated as a side effect of a
    word-order edit (see module docstring)."""
    return bool(PURE_TOKEN_RE.match(tok))


FUNCTION_WORDS = set(
    "ring sane punika puniki miwah utawi antuk saking ka olih sampun "
    "durung nenten wenten dados mangda yening duaning taler wantah".split()
)

VERB_PREFIXES = ("ng", "ny", "ma", "ka", "n", "m")
VERB_SUFFIXES = ("ang", "in")
VERB_MIN_LEN = 5


def is_verb_like(tok):
    if not is_pure_token(tok):
        return False
    low = tok.lower()
    if low in FUNCTION_WORDS:
        return False
    if len(low) < VERB_MIN_LEN:
        return False
    return low.startswith(VERB_PREFIXES) or low.endswith(VERB_SUFFIXES)


def verb_match_kind(tok):
    low = tok.lower()
    kinds = []
    if low.startswith(VERB_PREFIXES):
        kinds.append("prefix")
    if low.endswith(VERB_SUFFIXES):
        kinds.append("suffix")
    return "/".join(kinds)


# ---------------------------------------------------------------------------
# Perturbation rules. Each takes (sentence, rng) and returns either None (no
# applicable edit found) or (bad_sentence, edit_description). `bad_sentence`
# is ALWAYS " ".join(a permutation of sentence.split()) -- see module
# docstring for why this is the hard requirement of this whole script.
# ---------------------------------------------------------------------------

def swap_distant(sentence, rng):
    tokens = sentence.split()
    n = len(tokens)
    content_idx = {
        i for i in range(n - 1)  # never touch the final token (see docstring)
        if is_pure_token(tokens[i]) and len(tokens[i]) >= 3
        and tokens[i].lower() not in FUNCTION_WORDS
    }
    pairs = []
    for i in content_idx:
        for d in range(3, 7):
            j = i + d
            if j in content_idx:
                pairs.append((i, j))
    if not pairs:
        return None
    rng.shuffle(pairs)
    for i, j in pairs:
        if tokens[i].lower() == tokens[j].lower():
            continue
        new_tokens = tokens.copy()
        new_tokens[i], new_tokens[j] = new_tokens[j], new_tokens[i]
        if new_tokens == tokens:
            continue
        bad = " ".join(new_tokens)
        desc = (f"swap_distant: swapped '{tokens[i]}' (pos {i}) <-> "
                 f"'{tokens[j]}' (pos {j}), distance {j - i}")
        return bad, desc
    return None


def span_reversal(sentence, rng):
    tokens = sentence.split()
    n = len(tokens)
    # span [i, i+1, i+2]; i != 0 (not sentence-initial); i+2 must not be the
    # final token index (n-1) -- see module docstring.
    starts = [i for i in range(1, n) if i + 2 <= n - 2]
    if not starts:
        return None
    rng.shuffle(starts)
    for i in starts:
        a, b, c = tokens[i], tokens[i + 1], tokens[i + 2]
        if [a, b, c] == [c, b, a]:
            continue
        new_tokens = tokens.copy()
        new_tokens[i], new_tokens[i + 1], new_tokens[i + 2] = c, b, a
        if new_tokens == tokens:
            continue
        bad = " ".join(new_tokens)
        desc = (f"span_reversal: reversed span at pos {i}-{i+2}: "
                 f"'{a} {b} {c}' -> '{c} {b} {a}'")
        return bad, desc
    return None


def function_word_move(sentence, rng):
    tokens = sentence.split()
    n = len(tokens)
    src_candidates = [
        i for i in range(n - 1)  # never move the final token
        if is_pure_token(tokens[i]) and tokens[i].lower() in FUNCTION_WORDS
    ]
    if not src_candidates:
        return None
    rng.shuffle(src_candidates)
    for i in src_candidates:
        tok = tokens[i]
        dests = [j for j in range(0, n - 1) if abs(j - i) >= 2]  # never dest == last idx
        if not dests:
            continue
        rng.shuffle(dests)
        for j in dests:
            reduced = tokens[:i] + tokens[i + 1:]
            j_new = j if j < i else j - 1
            j_new = max(0, min(j_new, len(reduced)))
            new_tokens = reduced[:j_new] + [tok] + reduced[j_new:]
            if new_tokens == tokens:
                continue
            bad = " ".join(new_tokens)
            desc = (f"function_word_move: moved '{tok}' from position {i} "
                     f"to position {j} (distance {abs(j - i)})")
            return bad, desc
    return None


def verb_final(sentence, rng):
    tokens = sentence.split()
    n = len(tokens)
    candidates = [i for i in range(n - 1) if is_verb_like(tokens[i])]  # never i == last idx
    if not candidates:
        return None
    rng.shuffle(candidates)
    for i in candidates:
        tok = tokens[i]
        new_tokens = tokens[:i] + tokens[i + 1:] + [tok]
        if new_tokens == tokens:
            continue
        bad = " ".join(new_tokens)
        desc = (f"verb_final: moved verb-like token '{tok}' "
                 f"(matched {verb_match_kind(tok)}) from position {i} "
                 f"to sentence-final position")
        return bad, desc
    return None


def cyclic_rotate3(sentence, rng):
    tokens = sentence.split()
    n = len(tokens)
    starts = [i for i in range(0, n) if i + 2 <= n - 2]  # span must not include last idx
    if not starts:
        return None
    rng.shuffle(starts)
    for i in starts:
        a, b, c = tokens[i], tokens[i + 1], tokens[i + 2]
        new_tokens = tokens.copy()
        new_tokens[i], new_tokens[i + 1], new_tokens[i + 2] = c, a, b
        if new_tokens == tokens:
            continue
        bad = " ".join(new_tokens)
        desc = (f"cyclic_rotate3: rotated span at pos {i}-{i+2}: "
                 f"'{a} {b} {c}' -> '{c} {a} {b}'")
        return bad, desc
    return None


PHENOMENA = {
    "swap_distant": swap_distant,
    "span_reversal": span_reversal,
    "function_word_move": function_word_move,
    "verb_final": verb_final,
    "cyclic_rotate3": cyclic_rotate3,
}


# ---------------------------------------------------------------------------
# Source-quality guards -- reused logic, see module docstring.
# ---------------------------------------------------------------------------

def lex_score(text, lex):
    toks = [t for t in set(tokenize(text)) if len(t) >= 3]
    if not toks:
        return 0.0
    return sum(1 for t in toks if t in lex) / len(toks)


def evaluate_guards(sentence):
    """Independently evaluate each of the 3 required source-quality guards.
    Returns {guard_name: bool_tripped}, not short-circuited, so per-guard
    rejection counts are meaningful even when a sentence trips more than
    one guard at once."""
    words = [w.lower() for w in tokenize(sentence)]
    n = len(words) or 1
    en_frac = sum(1 for w in words if w in EN_MARKERS) / n
    ind_delta = lex_score(sentence, IND_LEX) - lex_score(sentence, BAN_LEX)
    return {
        "literal_backslash_n": LITERAL_BACKSLASH_N in sentence,
        "en_de_marker_frac": en_frac >= EN_MARKER_FRAC_MAX,
        "indonesian_dominant": ind_delta >= IND_DOMINANT_DELTA,
    }


def extract_sentences(dataset):
    """Flatten dataset['text'] into (doc_index, sentence) candidates that
    pass the length filter AND the 3-guard source-quality check. Returns
    (candidates, guard_report)."""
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


def is_permutation(good, bad):
    """The hard invariant: bad's whitespace tokens must be an EXACT multiset
    match of good's whitespace tokens. See module docstring."""
    return Counter(good.split()) == Counter(bad.split())


def build_phenomenon(name, fn, sentences, seed_offset):
    rng = random.Random(SEED + seed_offset)
    order = list(range(len(sentences)))
    rng.shuffle(order)
    pairs = []
    used_goods = set()
    violations = 0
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
        if not is_permutation(sent, bad):
            # Refuse to emit -- see module docstring's "hard requirement".
            # By construction this should never happen; if it does, it is a
            # bug in the rule function, not something to paper over.
            violations += 1
            continue
        used_goods.add(sent)
        pairs.append({
            "phenomenon": name,
            "good": sent,
            "bad": bad,
            "edit_description": desc,
            "source_index": doc_idx,
        })
    return pairs, violations


# ---------------------------------------------------------------------------
# Unigram baseline validation
# ---------------------------------------------------------------------------

def fit_unigram(train_ds):
    counts = Counter()
    for text in train_ds["text"]:
        counts.update(tokenize(text))
    total = sum(counts.values())
    vocab = len(counts)
    return counts, total, vocab


def unigram_logprob(sentence, counts, total, vocab):
    toks = tokenize(sentence)
    if not toks:
        return 0.0
    denom = total + vocab  # add-one (Laplace) smoothing
    return math.fsum(math.log((counts.get(t, 0) + 1) / denom) for t in toks)


def validate_unigram_immunity(all_pairs, counts, total, vocab):
    by_phenom = {}
    for p in all_pairs:
        by_phenom.setdefault(p["phenomenon"], []).append(p)

    table = {}
    overall_scores = []
    overall_ties = []
    for name, pairs in by_phenom.items():
        scores = []
        ties = []
        for p in pairs:
            lg = unigram_logprob(p["good"], counts, total, vocab)
            lb = unigram_logprob(p["bad"], counts, total, vocab)
            tie = abs(lg - lb) < 1e-9
            ties.append(tie)
            if tie:
                scores.append(0.5)
            else:
                scores.append(1.0 if lg > lb else 0.0)
        mean_score = sum(scores) / len(scores) if scores else float("nan")
        tie_rate = sum(ties) / len(ties) if ties else float("nan")
        passed = (not scores) or abs(mean_score - UNIGRAM_EXPECTED) <= UNIGRAM_TOLERANCE
        table[name] = {
            "n_pairs": len(pairs),
            "mean_score": round(mean_score, 6) if scores else None,
            "tie_rate": round(tie_rate, 6) if ties else None,
            "passed": passed,
        }
        overall_scores.extend(scores)
        overall_ties.extend(ties)

    overall_mean = sum(overall_scores) / len(overall_scores) if overall_scores else float("nan")
    overall_tie_rate = sum(overall_ties) / len(overall_ties) if overall_ties else float("nan")
    all_passed = all(v["passed"] for v in table.values())
    return {
        "per_phenomenon": table,
        "overall": {
            "n_pairs": len(overall_scores),
            "mean_score": round(overall_mean, 6) if overall_scores else None,
            "tie_rate": round(overall_tie_rate, 6) if overall_ties else None,
        },
        "expected_score": UNIGRAM_EXPECTED,
        "tolerance": UNIGRAM_TOLERANCE,
        "all_passed": all_passed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=str, default=DEFAULT_SOURCE,
                     help="HF dataset (save_to_disk format) with a 'text' column")
    args = ap.parse_args()

    t0 = time.time()
    source_path = args.source
    source_abs = source_path if Path(source_path).is_absolute() else str(ROOT / source_path)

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
    if guard_report["rejected_fraction"] >= GUARD_LOUD_WARN_FRACTION:
        print("", flush=True)
        print("!" * 70, flush=True)
        print(f"! WARNING: source-quality guard rejected "
              f"{guard_report['rejected_fraction']:.1%} of candidates -- "
              f"do not assume --source is clean just because it is the "
              f"current default.", flush=True)
        print("!" * 70, flush=True)
        print("", flush=True)
    print(f"extracted {len(sentences):,} candidate sentences "
          f"(>= {MIN_WORDS} words, >= {MIN_CHARS} chars, deduped, guard-passed)",
          flush=True)

    all_pairs = []
    per_phenom_report = {}
    total_violations = 0
    for offset, (name, fn) in enumerate(PHENOMENA.items()):
        print(f"=== phenomenon: {name} ===", flush=True)
        pairs, violations = build_phenomenon(name, fn, sentences, seed_offset=offset * 1009)
        total_violations += violations
        achieved = len(pairs)
        shortfall = max(0, TARGET_PER_PHENOMENON - achieved)
        print(f"{name}: achieved {achieved:,} / requested {TARGET_PER_PHENOMENON:,} "
              f"(shortfall {shortfall:,}, invariant violations refused {violations:,})",
              flush=True)
        all_pairs.extend(pairs)
        per_phenom_report[name] = {
            "requested": TARGET_PER_PHENOMENON,
            "achieved": achieved,
            "shortfall": shortfall,
            "invariant_violations_refused": violations,
            "examples": pairs[:3],
        }

    print(f"=== total pairs: {len(all_pairs):,} "
          f"(invariant violations refused across all phenomena: {total_violations:,}) ===",
          flush=True)

    # Hard, final, whole-dataset re-check of the permutation invariant. This
    # should never fail given build_phenomenon already refused violators --
    # it is a certification gate, not expected to ever trip.
    for p in all_pairs:
        assert is_permutation(p["good"], p["bad"]), (
            f"PERMUTATION INVARIANT VIOLATED in phenomenon={p['phenomenon']} "
            f"source_index={p['source_index']} -- this must never happen; "
            f"a rule function has a bug.")
    print("final whole-dataset permutation-invariant assertion: PASSED", flush=True)

    OUT_DATASET.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(all_pairs).save_to_disk(str(OUT_DATASET))
    print(f"saved dataset -> {OUT_DATASET}", flush=True)

    # --- unigram-immunity validation --------------------------------------
    print(f"=== fitting unigram baseline on {TRAIN_SOURCE} ===", flush=True)
    train_ds = load_from_disk(str(TRAIN_SOURCE))
    counts, total_tokens, vocab = fit_unigram(train_ds)
    print(f"unigram model: {total_tokens:,} tokens, {vocab:,} vocab "
          f"(from {len(train_ds):,} training docs)", flush=True)

    unigram_report = validate_unigram_immunity(all_pairs, counts, total_tokens, vocab)

    print("", flush=True)
    print(f"{'phenomenon':<22} {'n_pairs':>8} {'mean_score':>11} {'tie_rate':>9} {'status':>8}",
          flush=True)
    print("-" * 62, flush=True)
    for name, row in unigram_report["per_phenomenon"].items():
        status = "OK" if row["passed"] else "FAIL"
        print(f"{name:<22} {row['n_pairs']:>8,} {row['mean_score']:>11.4f} "
              f"{row['tie_rate']:>9.4f} {status:>8}", flush=True)
    print("-" * 62, flush=True)
    ov = unigram_report["overall"]
    print(f"{'OVERALL':<22} {ov['n_pairs']:>8,} {ov['mean_score']:>11.4f} "
          f"{ov['tie_rate']:>9.4f}", flush=True)
    print("", flush=True)

    if not unigram_report["all_passed"]:
        failing = [n for n, r in unigram_report["per_phenomenon"].items() if not r["passed"]]
        print("!" * 70, flush=True)
        print("! UNIGRAM-IMMUNITY VALIDATION FAILED", flush=True)
        print(f"! phenomena deviating from {UNIGRAM_EXPECTED} by more than "
              f"{UNIGRAM_TOLERANCE}: {failing}", flush=True)
        print("! This means the permutation invariant is broken for these "
              "phenomena -- they are NOT valid unigram-immune minimal pairs.",
              flush=True)
        print("!" * 70, flush=True)
    else:
        print("unigram-immunity validation: ALL PHENOMENA PASSED "
              f"(within {UNIGRAM_TOLERANCE} of {UNIGRAM_EXPECTED})", flush=True)

    # --- report -------------------------------------------------------------
    out = {
        "exp": "phase03b_hard_minimal_pairs",
        "created": datetime.now(timezone.utc).isoformat(),
        "motivation": (
            "phase03a's word_order_swap and preposition_stranding are pure "
            "token permutations, immune to unigram baselines by construction, "
            "but near ceiling (0.973/0.995) against a real trained model -- "
            "they separate garbage from trained but cannot rank several "
            "trained checkpoints against each other. This script builds 5 "
            "new, structurally harder pure-permutation phenomena "
            "(swap_distant, span_reversal, function_word_move, verb_final, "
            "cyclic_rotate3) to give that ranking task headroom, while "
            "re-deriving and CHECKING (not assuming) the same unigram-"
            "immunity guarantee, both per-emitted-pair (skip on violation) "
            "and via a final empirical unigram-baseline validation pass."
        ),
        "seed": SEED,
        "source": source_abs,
        "train_source": str(TRAIN_SOURCE),
        "filters": {"min_words": MIN_WORDS, "min_chars": MIN_CHARS},
        "source_quality_guard": {
            "purpose": (
                "Same 3 independent re-checks phase03a uses, applied here "
                "regardless of what --source claims to already have "
                "filtered."
            ),
            "thresholds": {
                "en_de_marker_frac_max": EN_MARKER_FRAC_MAX,
                "literal_backslash_n_sequence": True,
                "indonesian_dominant_delta": IND_DOMINANT_DELTA,
            },
            **guard_report,
        },
        "doc_counts": {
            "source_documents": n_docs,
            "candidate_sentences": len(sentences),
        },
        "target_per_phenomenon": TARGET_PER_PHENOMENON,
        "total_pairs": len(all_pairs),
        "invariant_violations_refused_total": total_violations,
        "phenomena": per_phenom_report,
        "output_dataset": str(OUT_DATASET),
        "unigram_validation": unigram_report,
        "elapsed_s": round(time.time() - t0, 1),
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(__import__("json").dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote report -> {RESULTS}", flush=True)

    # --- summary table --------------------------------------------------------
    print("", flush=True)
    print(f"{'phenomenon':<22} {'achieved':>10} {'requested':>10} {'shortfall':>10}", flush=True)
    print("-" * 56, flush=True)
    for name, rep in per_phenom_report.items():
        print(f"{name:<22} {rep['achieved']:>10,} {rep['requested']:>10,} {rep['shortfall']:>10,}",
              flush=True)
    print("-" * 56, flush=True)
    print(f"{'TOTAL':<22} {len(all_pairs):>10,}", flush=True)
    print("", flush=True)
    print("PHASE03B COMPLETE", flush=True)


if __name__ == "__main__":
    main()
