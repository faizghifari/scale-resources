#!/usr/bin/env python
"""Hard minimal pairs: forced-choice grammaticality, unigram-immune BY CONSTRUCTION.

WHY FORCED CHOICE IS THE RIGHT INSTRUMENT HERE
----------------------------------------------
An absolute quality scale needs annotators (or judges) to share a threshold. On a
dialect continuum they do not: the two Cirebonese annotators agree at kappa
-0.023, i.e. at chance, because 60.6% of comparable daily vocabulary is identical
between Cirebonese Bagongan and Javanese Ngoko. Forced choice removes the
threshold from the task -- nobody has to say how good the text is, only which of
two variants is better -- which is why this, not the 3-point sheet, is the
instrument for Cirebonese and for every language added after it.

THE HARD REQUIREMENT: UNIGRAM IMMUNITY BY CONSTRUCTION
------------------------------------------------------
A unigram model scores a sentence as a function of its token MULTISET alone,
order-blind. Every perturbation here is a pure PERMUTATION of the whitespace
tokens of the source: `bad` reorders `good.split()` and rejoins with single
spaces. No token is ever added, deleted or internally altered. So a bag-of-words
baseline must assign good and bad IDENTICAL scores -- an exact tie, by
mathematical necessity rather than by luck, which is 0.500 with ties at 0.5.

This is why the SUBSTITUTION phenomena are gone rather than down-weighted. The
earlier easy set deleted a word and inserted a different one, which changes which
words are present, so a model with no syntax at all -- just "which words are
frequent in this language" -- got most of the signal for free: measured against a
unigram baseline, clitic_misuse scored 0.962, affix_substitution 0.940 and
function_word_substitution 0.791. Those are frequency tests wearing a grammar
label. The permutation invariant makes that class of error structurally
impossible instead of something a threshold has to catch, so it is enforced twice
-- per emitted pair (skip, never silently "fix") and as an assert over the whole
dataset before anything is written -- and then re-derived empirically by the
validate stage.

    python -m scaleres.eval.minimal_pairs build --lang cirebonese \\
        --source /home/haznitrama/Cirebonese/corpus/textbook/txt --n 4000
    python -m scaleres.eval.minimal_pairs validate --lang cirebonese \\
        --train dataset/cpt/cbn_expanded_v4_train
    python -m scaleres.eval.minimal_pairs score --lang cirebonese \\
        --model models/Cirebonese-SmallLM
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTDIR = ROOT / "dataset/eval/minimal_pairs"
RESULTS = ROOT / "autoresearch/experiments/results"

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# A unigram baseline MUST land here. Deviation is not a quality signal, it is
# evidence that a rule function broke the permutation invariant.
UNIGRAM_EXPECTED = 0.5
UNIGRAM_TOLERANCE = 0.01

# Verb-ish affixes, used only to aim `verb_final`. Per language, and allowed to
# be empty: where it is empty the phenomenon degrades to moving a CONTENT word to
# final position, which is still a pure permutation and still tests word order,
# but is not specifically a verb-placement test. That degradation is recorded in
# the manifest rather than hidden, because it changes what the number means.
VERB_AFFIX = {
    "balinese": {"prefix": ("ma", "nga", "ny", "me", "n"), "suffix": ("ang", "in", "a")},
    "cirebonese": {"prefix": ("ma", "nga", "ny", "di", "ke", "n"), "suffix": ("ake", "aken", "i", "an")},
    "minangkabau": {"prefix": ("ma", "manga", "ba", "di", "ta"), "suffix": ("an", "i", "kan")},
    "acehnese": {"prefix": ("meu", "peu", "teu", "di"), "suffix": ("an", "i")},
    "buginese": {"prefix": ("ma", "map", "ri", "pa"), "suffix": ("eng", "i", "ang")},
}
LANGS = sorted(VERB_AFFIX)

MIN_TOKENS, MAX_TOKENS = 8, 60
N_FUNCTION_WORDS = 40


def toks(t):
    return t.split()


def is_wordlike(tok):
    return bool(WORD_RE.fullmatch(tok))


# ---------------------------------------------------------------- perturbations
# Every one of these returns a reordering of `ts` or None. None means "this
# sentence does not support this phenomenon", which is always preferable to
# emitting a pair that does not test what it claims.

def swap_distant(ts, rng, fw, affix):
    """Swap two content words 3-6 positions apart. Adjacent swaps are the easiest
    possible word-order violation -- a bigram model sees the disagreement at one
    position -- so distance is what gives a real model room to spread out."""
    idx = [i for i, t in enumerate(ts) if is_wordlike(t) and t.lower() not in fw]
    cands = [(i, j) for i in idx for j in idx if 3 <= j - i <= 6]
    if not cands:
        return None
    i, j = rng.choice(cands)
    out = list(ts)
    out[i], out[j] = out[j], out[i]
    return out


def span_reversal(ts, rng, fw, affix):
    """Reverse a contiguous span of 3-5 tokens."""
    n = len(ts)
    L = rng.choice([3, 4, 5])
    if n < L + 2:
        return None
    s = rng.randrange(0, n - L)
    out = list(ts)
    out[s:s + L] = list(reversed(out[s:s + L]))
    return out if out != list(ts) else None


def function_word_move(ts, rng, fw, affix):
    """Move a function word to a different position. Function words carry the
    syntax, so displacing one breaks structure while leaving content intact."""
    idx = [i for i, t in enumerate(ts) if t.lower() in fw]
    if not idx:
        return None
    i = rng.choice(idx)
    rest = ts[:i] + ts[i + 1:]
    opts = [j for j in range(len(rest) + 1) if abs(j - i) >= 2]
    if not opts:
        return None
    j = rng.choice(opts)
    return rest[:j] + [ts[i]] + rest[j:]


def _verb_like(tok, affix):
    t = tok.lower()
    return (any(t.startswith(p) for p in affix["prefix"])
            or any(t.endswith(s) for s in affix["suffix"]))


def verb_final(ts, rng, fw, affix):
    """Move a verb to the end of the sentence."""
    cand = [i for i, t in enumerate(ts)
            if is_wordlike(t) and t.lower() not in fw and _verb_like(t, affix)]
    if not cand:
        # documented degradation: any content word, not specifically a verb
        cand = [i for i, t in enumerate(ts)
                if is_wordlike(t) and t.lower() not in fw]
    cand = [i for i in cand if i < len(ts) - 2]
    if not cand:
        return None
    i = rng.choice(cand)
    return ts[:i] + ts[i + 1:] + [ts[i]]


def cyclic_rotate3(ts, rng, fw, affix):
    """Rotate three consecutive tokens (a b c -> c a b). No token is adjacent to
    its original neighbours, but every token stays near its original position."""
    if len(ts) < 5:
        return None
    s = rng.randrange(0, len(ts) - 3)
    out = list(ts)
    a, b, c = out[s:s + 3]
    out[s:s + 3] = [c, a, b]
    return out if out != list(ts) else None


PHENOMENA = {
    "swap_distant": swap_distant,
    "span_reversal": span_reversal,
    "function_word_move": function_word_move,
    "verb_final": verb_final,
    "cyclic_rotate3": cyclic_rotate3,
}


# --------------------------------------------------------------------- sourcing

def read_source(source):
    """Sentences from a directory of .txt (the OCR'd human corpora), a .jsonl,
    or an HF dataset saved with save_to_disk.

    Human text is preferable to anything generated: pairs built from a
    generator's own output test the generator's habits, not the language.
    """
    p = Path(source)
    if not p.is_absolute():
        p = ROOT / source
    texts = []
    if p.is_dir() and (p / "dataset_info.json").exists():
        from datasets import load_from_disk
        texts = [x for x in load_from_disk(str(p))["text"] if x]
    elif p.is_dir():
        for f in sorted(p.rglob("*.txt")):
            texts.append(f.read_text(encoding="utf-8", errors="replace"))
    elif p.suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                texts.append(json.loads(line).get("text", ""))
    else:
        raise SystemExit(f"unsupported source: {p}")
    sents = []
    for t in texts:
        for s in re.split(r"(?<=[.!?])\s+|\n+", t):
            ts = toks(s.strip())
            if MIN_TOKENS <= len(ts) <= MAX_TOKENS and sum(
                    1 for x in ts if is_wordlike(x)) / len(ts) >= 0.8:
                sents.append(" ".join(ts))
    return sents


def function_words(sents, k=N_FUNCTION_WORDS):
    """Top-k tokens by frequency.

    Frequency-derived on purpose: a curated list would have to be written per
    language and would silently stop the builder from porting. min and ace have
    usable lexicons, but bug's is written in a notation the language is not
    written in (12% of bug headwords and 24% of mak carry schwa/glottal/IPA
    characters), so a lexicon-dependent builder would produce junk for bug while
    appearing to work.
    """
    c = Counter(w.lower() for s in sents for w in toks(s) if is_wordlike(w))
    return {w for w, _ in c.most_common(k)}


# ------------------------------------------------------------------------ build

def build(lang, source, n_per, seed):
    rng = random.Random(seed)
    sents = read_source(source)
    if not sents:
        raise SystemExit(f"no usable sentences in {source}")
    fw = function_words(sents)
    affix = VERB_AFFIX[lang]
    rng.shuffle(sents)
    pairs, skipped, degraded = [], Counter(), Counter()
    for name, fn in PHENOMENA.items():
        made = 0
        for si, s in enumerate(sents):
            if made >= n_per:
                break
            ts = toks(s)
            out = fn(ts, rng, fw, affix)
            if out is None:
                skipped[name] += 1
                continue
            bad = " ".join(out)
            # THE INVARIANT, PER PAIR. Skip, never "fix": a repaired pair is a
            # pair whose phenomenon is no longer what the label says.
            if sorted(out) != sorted(ts) or bad == s:
                skipped[name + ":invariant"] += 1
                continue
            if name == "verb_final" and not any(
                    _verb_like(t, affix) for t in ts if is_wordlike(t)):
                degraded[name] += 1
            pairs.append({"phenomenon": name, "good": s, "bad": bad,
                          "source_index": si})
            made += 1
        if made < n_per:
            print(f"  WARNING {name}: only {made}/{n_per} pairs available")
    # THE INVARIANT, WHOLE DATASET. A rule function with a bug must not be able
    # to reach disk.
    for p in pairs:
        assert sorted(toks(p["good"])) == sorted(toks(p["bad"])), (
            f"PERMUTATION INVARIANT VIOLATED in {p['phenomenon']} "
            f"source_index={p['source_index']} -- a rule function has a bug")
    out_dir = OUTDIR / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pairs.jsonl", "w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    man = {
        "lang": lang, "source": str(source), "n_sentences": len(sents),
        "n_pairs": len(pairs), "n_per_phenomenon_target": n_per,
        "by_phenomenon": dict(Counter(p["phenomenon"] for p in pairs)),
        "skipped": dict(skipped), "seed": seed,
        "function_words_derived": sorted(fw)[:20],
        "verb_affix_configured": bool(affix["prefix"] or affix["suffix"]),
        "verb_final_degraded_to_content_word": degraded.get("verb_final", 0),
        "permutation_invariant": "asserted per pair and over the whole dataset",
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(f"built {len(pairs):,} pairs -> {out_dir}/pairs.jsonl")
    for k, v in man["by_phenomenon"].items():
        print(f"  {k:22s} {v:>7,}")
    if man["verb_final_degraded_to_content_word"]:
        print(f"  note: verb_final fell back to a content word on "
              f"{man['verb_final_degraded_to_content_word']} pairs")
    return man


# --------------------------------------------------------------------- validate

def fit_unigram(texts):
    c = Counter()
    for t in texts:
        c.update(toks(t))
    return c, sum(c.values()), len(c)


def _uni_logp(ts, c, total, vocab):
    return sum(math.log((c.get(t, 0) + 1) / (total + vocab)) for t in ts)


def validate(lang, train):
    pairs = [json.loads(l) for l in
             (OUTDIR / lang / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    texts = read_source(train)
    c, total, vocab = fit_unigram(texts)
    print(f"unigram model: {total:,} tokens, {vocab:,} vocab from {len(texts):,} units")
    per = {}
    for name in PHENOMENA:
        ps = [p for p in pairs if p["phenomenon"] == name]
        if not ps:
            continue
        sc, ties = [], 0
        for p in ps:
            g = _uni_logp(toks(p["good"]), c, total, vocab)
            b = _uni_logp(toks(p["bad"]), c, total, vocab)
            if math.isclose(g, b, rel_tol=0, abs_tol=1e-9):
                sc.append(0.5)
                ties += 1
            else:
                sc.append(1.0 if g > b else 0.0)
        mean = sum(sc) / len(sc)
        per[name] = {"n_pairs": len(ps), "mean_score": round(mean, 4),
                     "tie_rate": round(ties / len(ps), 4),
                     "passed": abs(mean - UNIGRAM_EXPECTED) <= UNIGRAM_TOLERANCE}
    allp = all(r["passed"] for r in per.values())
    print(f"\n{'phenomenon':<22}{'n':>8}{'mean':>9}{'ties':>9}{'status':>9}")
    for name, r in per.items():
        print(f"{name:<22}{r['n_pairs']:>8,}{r['mean_score']:>9.4f}"
              f"{r['tie_rate']:>9.4f}{'OK' if r['passed'] else 'FAIL':>9}")
    if not allp:
        bad = [n for n, r in per.items() if not r["passed"]]
        print(f"\nUNIGRAM-IMMUNITY VALIDATION FAILED for {bad}.\n"
              f"These are NOT valid unigram-immune pairs -- the permutation "
              f"invariant is broken for them. Do not score a model on them.")
    else:
        print(f"\nunigram immunity: ALL PASSED (within {UNIGRAM_TOLERANCE} "
              f"of {UNIGRAM_EXPECTED})")
    rep = {"lang": lang, "train": str(train), "per_phenomenon": per,
           "all_passed": allp, "expected": UNIGRAM_EXPECTED,
           "tolerance": UNIGRAM_TOLERANCE,
           "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"minimal_pairs_validate_{lang}.json").write_text(
        json.dumps(rep, indent=1, ensure_ascii=False))
    return rep


# ------------------------------------------------------------------------ score

def score(lang, model_path, batch=8):
    """Forced choice: does the model assign higher log-likelihood to `good`?"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    pairs = [json.loads(l) for l in
             (OUTDIR / lang / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)

    def logp(texts):
        out = []
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                      max_length=256).to(dev)
            with torch.no_grad():
                logits = model(**enc).logits.float().log_softmax(-1)
            ids, mask = enc["input_ids"], enc["attention_mask"]
            tgt = ids[:, 1:]
            lp = logits[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            lp = lp * mask[:, 1:]
            out += lp.sum(-1).tolist()
        return out

    gl = logp([p["good"] for p in pairs])
    bl = logp([p["bad"] for p in pairs])
    per = {}
    for name in PHENOMENA:
        idx = [i for i, p in enumerate(pairs) if p["phenomenon"] == name]
        if not idx:
            continue
        s = [1.0 if gl[i] > bl[i] else (0.5 if gl[i] == bl[i] else 0.0) for i in idx]
        per[name] = {"n_pairs": len(idx), "accuracy": round(sum(s) / len(s), 4)}
    overall = round(sum(r["accuracy"] * r["n_pairs"] for r in per.values())
                    / max(1, sum(r["n_pairs"] for r in per.values())), 4)
    print(f"\n{'phenomenon':<22}{'n':>8}{'accuracy':>10}")
    for name, r in per.items():
        print(f"{name:<22}{r['n_pairs']:>8,}{r['accuracy']:>10.4f}")
    print(f"{'OVERALL':<22}{sum(r['n_pairs'] for r in per.values()):>8,}{overall:>10.4f}")
    rep = {"lang": lang, "model": str(model_path), "per_phenomenon": per,
           "overall": overall, "chance": 0.5,
           "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^a-z0-9]+", "_", str(model_path).lower()).strip("_")[-60:]
    (RESULTS / f"minimal_pairs_score_{lang}__{name}.json").write_text(
        json.dumps(rep, indent=1, ensure_ascii=False))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "validate", "score"])
    ap.add_argument("--lang", required=True, choices=LANGS)
    ap.add_argument("--source", default="", help="build: human text to build from")
    ap.add_argument("--train", default="", help="validate: corpus to fit the unigram on")
    ap.add_argument("--model", default="", help="score: model dir or hub id")
    ap.add_argument("--n", type=int, default=2000, help="pairs per phenomenon")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.stage == "build":
        if not a.source:
            raise SystemExit("build needs --source")
        build(a.lang, a.source, a.n, a.seed)
    elif a.stage == "validate":
        if not a.train:
            raise SystemExit("validate needs --train")
        validate(a.lang, a.train)
    else:
        if not a.model:
            raise SystemExit("score needs --model")
        score(a.lang, a.model)


if __name__ == "__main__":
    main()
