"""Retrieve topically-matched parallel SENTENCE pairs to put in a generation prompt.

Motivated by Aycock et al., "Can LLMs Really Learn to Translate a Low-Resource
Language from One Grammar Book?" (ICLR 2025, arXiv 2409.19151): almost all of a
grammar book's benefit comes from its PARALLEL EXAMPLES, not its grammatical
explanations. Their ablation puts grammar prose at +0.7 chrF++ into Kalamang,
while removing the parallel data costs up to 8 points; on Nepali the parallel
sentences alone beat the whole book by 4 chrF++. Ravikumar et al.
(arXiv 2607.22376) reach the same ordering and add one refinement -- codified,
structured rules do help, narrative descriptions do not.

The current generator prompt has lexicon glosses and no examples (F39), so this
supplies the ingredient the literature says matters most.

DISTINCT FROM THE block_shot FAILURE. Adding two real PASSAGES as style
exemplars once drove 85% of generations under the length floor (S1.3). These are
sentence-level aligned pairs, ~1-2 lines each, shown as translation
demonstrations rather than as style to imitate -- a different intervention that
happens to sit near a known failure, so the length distribution must be checked
in any A/B, not assumed.
"""
from __future__ import annotations

import os
import re
import threading
from functools import lru_cache
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")

# id/target column names differ per corpus; both are handled.
# CIREBONESE IS DELIBERATELY ABSENT (F53/F55). Every Cirebonese parallel corpus
# on disk fails the language audit on its TARGET side: id_cbn_127k 11.2% pure,
# jv_cbn_24k 8.8%, su_cbn_28k 5.8%, cirebonese_annotation-bt80 7.5%,
# combined_705k 6.2%. The text is Javanese krama under a Cirebonese label
# ("saged ateges", "meniko satunggaling", "ingkang damel saking godhong"), so a
# parallel-example arm for Cirebonese teaches the generator Javanese. Asking for
# Cirebonese hints raises rather than silently returning nothing, because a
# silent empty list is what let this run unnoticed for months.
# 2026-09-04: Cirebonese is BACK, pointed at the tiered corpus rather than the
# raw one. F53 disabled it because every cbn parallel corpus is Javanese on the
# target side at the corpus level (5.8-11.2% pure). cbn_tierB is the surviving
# slice of exactly those corpora -- 9,513 pairs that clear a threshold admitting
# only 10% of known Javanese, at a Cerbon-Dermayu marker ratio of 1.2-5.9
# against real Javanese's 0.01. The corpora were unusable; this slice of them
# is the best parallel data that exists for this language.
SOURCES = {
    "balinese": (ROOT / "dataset/parallel/3lang/balinese_annotation-filter_bt-valid-pct_85",
                 "indonesian", "balinese"),
    "cirebonese": (ROOT / "dataset/cpt/cbn_tierB", "indonesian", "text"),
}
NO_PARALLEL = {}

# Minimum s_disc for a pair's TARGET side to enter the index. The scorer is
# validated for language discrimination only (94-98% recall) and is chance-level
# on quality, which is the right instrument here: the defect being excluded is a
# wrong-language defect. Threshold is the midpoint between the language's real
# corpus anchor and its strongest screened rival.
_MIN_TGT_PURITY = float(os.environ.get("E2_PARALLEL_MIN_SDISC", "nan"))
MAX_PAIRS = int(os.environ.get("E2_PARALLEL_INDEX_SIZE", "60000"))
MIN_CHARS, MAX_CHARS = 40, 320       # sentence-scale, not passage-scale
WORD = re.compile(r"[a-z]{4,}")
# Indonesian function words carry no topical signal and would dominate overlap.
STOP = {"yang", "dari", "untuk", "dengan", "pada", "adalah", "dalam", "atau",
        "juga", "akan", "telah", "tidak", "oleh", "sebagai", "dapat", "lebih",
        "karena", "tersebut", "ini", "itu", "para", "serta", "hingga", "agar"}


def _toks(t: str) -> set[str]:
    return {w for w in WORD.findall((t or "").lower()) if w not in STOP}


_INDEX_LOCK = threading.Lock()


def warm(lang: str) -> None:
    """Build the index up front. Call before starting a thread pool.

    `load_from_disk` goes through tqdm's thread_map, which races on its class
    level `_lock` when several worker threads enter it at once -- the failure is
    an opaque `AttributeError: _lock` from inside tqdm, not from this code.
    """
    with _INDEX_LOCK:
        _index(lang)


def _purity_threshold(lang: str) -> float:
    import math
    if not math.isnan(_MIN_TGT_PURITY):
        return _MIN_TGT_PURITY
    from s_disc import ANCHORS
    anc = ANCHORS[lang]
    # Balinese is not screened by the Cirebonese scorer, so it cannot be a rival.
    rivals = {k: v for k, v in anc.items()
              if k not in ("real_target", "real_balinese")}
    return (anc["real_target"] + max(rivals.values())) / 2


@lru_cache(maxsize=4)
def _index(lang: str):
    """(pairs, inverted_index). Built once per process.

    Pairs whose target side fails the language gate are dropped: a retrieval
    index is only as good as the language of what it serves (F53).
    """
    from datasets import load_from_disk
    from s_disc import s_disc_score
    if lang in NO_PARALLEL:
        raise ValueError(f"no usable parallel corpus for {lang}. {NO_PARALLEL[lang]}")
    thr = _purity_threshold(lang)
    n_lang_drop = 0
    path, src_col, tgt_col = SOURCES[lang]
    d = load_from_disk(str(path))
    n = min(MAX_PAIRS, len(d))
    step = max(1, len(d) // n)
    pairs, inv = [], {}
    for i in range(0, len(d), step):
        if len(pairs) >= n:
            break
        r = d[i]
        s, t = (r.get(src_col) or "").strip(), (r.get(tgt_col) or "").strip()
        # Sentence-scale only. Long rows are what made block_shot collapse.
        if not (MIN_CHARS <= len(s) <= MAX_CHARS and MIN_CHARS <= len(t) <= MAX_CHARS):
            continue
        if s_disc_score(t, lang) < thr:
            n_lang_drop += 1
            continue
        j = len(pairs)
        pairs.append((s, t))
        for w in _toks(s):
            inv.setdefault(w, []).append(j)
    if not pairs:
        raise ValueError(
            f"{lang}: no parallel pair survived the language gate (thr {thr:+.3f}); "
            f"{n_lang_drop} dropped. The corpus is not in the target language.")
    print(f"[parallel_hints] {lang}: {len(pairs):,} pairs indexed, "
          f"{n_lang_drop:,} dropped by language gate (thr {thr:+.3f})", flush=True)
    return pairs, inv


def parallel_hints(exemplar: str, lang: str, k: int = 4) -> list[tuple[str, str]]:
    """Top-k parallel pairs whose Indonesian side shares the most content words."""
    if lang not in SOURCES:
        return []
    pairs, inv = _index(lang)
    q = _toks(exemplar)
    if not q or not pairs:
        return []
    score: dict[int, int] = {}
    for w in q:
        for j in inv.get(w, ())[:400]:      # cap: a few words are very common
            score[j] = score.get(j, 0) + 1
    if not score:
        return []
    best = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    # require at least two shared content words, else the "example" is unrelated
    return [pairs[j] for j, sc in best if sc >= 2]


def render(hints: list[tuple[str, str]], lang_label: str) -> str:
    if not hints:
        return ""
    body = "\n".join(f"- Indonesia: {s}\n  {lang_label}: {t}" for s, t in hints)
    return (f"\nContoh kalimat paralel (Indonesia -> {lang_label}), "
            f"perhatikan gaya dan tata bahasanya:\n{body}\n")


# ---------------------------------------------------------------------------
# Real target-language passages as a style anchor.
#
# This sits directly on top of the S1.3 `block_shot` failure: adding two real
# PASSAGES as style exemplars once drove 85% of generations under the length
# floor. F41 showed sentence-level parallel PAIRS do not trigger that, so the
# open question is whether the collapse came from real monolingual text as such,
# or from how it was presented. Two differences here, both deliberate:
#   * passages are length-capped to roughly a paragraph, not whole documents
#   * they are framed as "authentic writing to notice the style of", not as
#     something to imitate or continue
# The length distribution must be reported for any arm using this. That is the
# whole point of the experiment.

# Must be a corpus DISJOINT from the eval floor: these passages go into the
# generation prompt verbatim, so anything drawn from an eval document would be
# copied into the synthetic corpus and then evaluated against itself.
# cbn_train_disjoint is the training half of the split built by
# build_cbn_eval_floor (F56); cbn_clean_v3_train is NOT safe -- 188 of the 400
# eval documents come from it.
REAL_SOURCES = {
    "cirebonese": ROOT / "dataset/cpt/cbn_train_disjoint",
    "balinese": ROOT / "dataset/cpt/ban_clean_v6_train",
}
REAL_MIN, REAL_MAX = 150, 420


# A style anchor has to be prose. Tables, numbered inventories and glossaries
# survive a pure length filter and then teach the generator to emit pipes and
# list numbering. Caught on Cirebonese, whose corpus is largely textbook
# material: the first anchor served was "| 13. | Lare sekawan istri sedaya |".
_JUNK_CHARS = re.compile(r"[|\t]")
_LEADING_ENUM = re.compile(r"^\s*\(?\d+[.)]\s")
# Exercise material is the dominant non-prose form in these textbook corpora and
# a pure length filter passes it. Two shapes, both observed in served anchors:
# lettered options ("a. ... b. ... c. ...") and numbered question stems.
_MCQ_OPTS = re.compile(r"(?:(?:^|\s)[a-e][.)]\s+\S)")
_Q_STEM = re.compile(r"(?:^|\s)\d+[.)]\s+[A-Z\u00c0-\u024f]")
# Dialogue scripts ("Nurul : ...") are a register, not junk, but a run of them
# is a play transcript rather than the connected prose a style anchor wants.
_SPEAKER = re.compile(r"^\s*[A-Z][\w\u00c0-\u024f]{1,15}\s*:\s", re.M)


def _is_prose(t: str) -> bool:
    if _JUNK_CHARS.search(t):
        return False
    letters = sum(c.isalpha() for c in t)
    if letters < 0.6 * len(t):          # digit/punctuation-heavy
        return False
    if len(_MCQ_OPTS.findall(t)) >= 3:  # a., b., c. -- an exercise
        return False
    if len(_Q_STEM.findall(t)) >= 2:    # numbered question stems
        return False
    if len(_SPEAKER.findall(t)) >= 3:   # play/dialogue transcript
        return False
    lines = [ln for ln in t.splitlines() if ln.strip()]
    if lines and sum(bool(_LEADING_ENUM.match(ln)) for ln in lines) > len(lines) / 2:
        return False
    return t.count(" ") >= 12           # a paragraph, not a caption


def _paragraphs(text: str):
    """Paragraph-scale chunks from a document.

    Whole-document length filtering is far too strict on Cirebonese: its corpus
    averages ~1,300 characters per document, so requiring 150-420 admitted only
    229 of 3,164 documents. Splitting on blank lines first, then packing
    sentences, uses the same corpus properly.
    """
    for block in re.split(r"\n\s*\n", text or ""):
        block = block.strip()
        if not block:
            continue
        if len(block) <= REAL_MAX:
            yield block
            continue
        buf = ""
        for sent in re.split(r"(?<=[.!?])\s+", block):
            if len(buf) + len(sent) + 1 <= REAL_MAX:
                buf = f"{buf} {sent}".strip()
            else:
                if buf:
                    yield buf
                buf = sent[:REAL_MAX]
        if buf:
            yield buf


@lru_cache(maxsize=4)
def _real_pool(lang: str):
    from datasets import load_from_disk
    d = load_from_disk(str(REAL_SOURCES[lang]))
    col = "text" if "text" in d.column_names else d.column_names[0]
    # Same degenerate-text detector the synthetic corpora go through: OCR'd
    # textbook pages carry repetition loops ("pisan ndodoke pisan ndodoke
    # pisan ndodoke tambah tambah tambah") that read as fluent to a length or
    # character-class filter and are exactly what a style anchor must not teach.
    from scaleres.dataprep.quality_utils import evaluate_text, LANG_CONFIGS
    from s_disc import s_disc_score
    cfg = LANG_CONFIGS[lang]

    out, seen = [], set()
    step = max(1, len(d) // 40000)
    for i in range(0, len(d), step):
        for chunk in _paragraphs((d[i][col] or "").strip()):
            if not (REAL_MIN <= len(chunk) <= REAL_MAX):
                continue
            if not _is_prose(chunk):
                continue
            if not evaluate_text(chunk, cfg, lid=None).ok:
                continue
            # Language gate, same threshold as everything else (F53/F55). These
            # corpora are textbooks, so some chunks are grammar lessons written
            # largely in Indonesian; they are real, but they are not anchors for
            # the target language.
            if s_disc_score(chunk, lang) < _purity_threshold(lang):
                continue
            k = chunk[:120]
            if k in seen:
                continue
            seen.add(k)
            out.append(chunk)
        if len(out) >= 20000:
            break
    if not out:
        raise ValueError(f"{lang}: real-passage pool is empty")
    return out


def warm_real(lang: str) -> None:
    with _INDEX_LOCK:
        _real_pool(lang)


def real_hints(seed_key: str, lang: str, k: int = 2) -> list[str]:
    """k real passages, chosen deterministically from `seed_key`.

    Selection is random rather than topic-matched on purpose: this arm tests
    whether real text helps as a STYLE anchor, so matching it to the topic would
    confound style with content.
    """
    import random as _r
    if lang not in REAL_SOURCES:
        return []
    pool = _real_pool(lang)
    if not pool:
        return []
    rng = _r.Random(seed_key)
    return [pool[rng.randrange(len(pool))] for _ in range(min(k, len(pool)))]


def render_real(passages: list[str], lang_label: str) -> str:
    if not passages:
        return ""
    body = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages))
    return (f"\nContoh tulisan asli dalam bahasa {lang_label} "
            f"(perhatikan gayanya saja, JANGAN disalin atau dilanjutkan):\n{body}\n")
