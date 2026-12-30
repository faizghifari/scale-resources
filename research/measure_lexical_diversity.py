#!/usr/bin/env python
"""Lexical diversity at matched token budgets -- the instrument behind F71.

F71 found that synthetic Balinese fails to help at scale not because it repeats
itself (it produces MORE novel 5-grams per token than real text) but because it
is lexically THIN: it recombines a smaller vocabulary. The measurement that tied
that defect to the training result was coverage of the evaluation set's word
types, since out-of-distribution perplexity is dominated by words the model has
never seen.

This reimplements those three metrics so that decoding-parameter sweeps can be
scored on the same axis F71 identified, instead of on a fresh one:

  ttr             types / tokens at a matched budget. Lower = thinner.
  novel_5gram     fraction of 5-grams not seen earlier in the same corpus.
                  F71's point is that this can look HEALTHY while ttr is bad,
                  so reporting it guards against declaring victory on the wrong
                  number.
  eval_coverage   fraction of the eval set's word types that appear at all.
                  This is the one that predicts downstream perplexity.

Budgets matter more than totals: a bigger corpus trivially covers more types, so
every corpus is truncated to the same token count before it is scored. Compare
only within a budget column.

NOTE ON COMPARABILITY: F71 quoted coverage against an eval vocabulary of 3,457
types. That exact subsample was not saved, so absolute coverage here will differ
from the numbers in F71. Differences BETWEEN corpora scored by this script at
the same budget against the same --eval set are valid; do not paste these into
a table beside F71's.

    python -m research.measure_lexical_diversity \
        --eval dataset/cpt/ban_clean_v6_val \
        --real dataset/cpt/ban_clean_v6_train \
        --corpus base=dataset/synthetic_clean/ban_100M_real2/clean.jsonl \
        --budgets 1 4 8
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORD = re.compile(r"[A-Za-zÀ-ÿ']+")


def words(text: str):
    return WORD.findall(text.lower())


def iter_texts(spec: str):
    """A saved HF dataset dir, a generation shard dir, or a .jsonl file.

    Generation runs land as a directory of shard_00000.jsonl files, which is a
    directory but NOT an HF dataset -- load_from_disk would raise on it. Shards
    are read in sorted order so a truncated budget always takes the same
    documents, which is what makes cells comparable.
    """
    p = Path(spec) if Path(spec).is_absolute() else ROOT / spec
    # Three directory layouts occur here: generation shards (shard_*.jsonl),
    # filter output (a single clean.jsonl), and a saved HF dataset. Only the
    # last is what load_from_disk understands, so check for the jsonl forms
    # first -- a filtered cell otherwise raises FileNotFoundError and silently
    # drops out of the comparison table.
    shards = []
    if p.is_dir():
        shards = sorted(p.glob("shard_*.jsonl")) or sorted(p.glob("clean.jsonl")) \
            or sorted(p.glob("*.jsonl"))
    if shards:
        for sh in shards:
            with open(sh) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    o = json.loads(line)
                    t = o.get("text")
                    if t:
                        yield t
        return
    if p.is_dir():
        from datasets import load_from_disk
        d = load_from_disk(str(p))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        for t in d["text"]:
            yield t
    else:
        with open(p) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                t = o.get("text") or o.get("output") or o.get("content")
                if t:
                    yield t


def paired_coverage_delta(a_types, b_types, eval_types, n_boot, rng):
    """95% CI on (coverage_B - coverage_A), resampling document SLOTS jointly.

    Why the difference and not the absolute value: coverage is a set UNION over
    documents, and bootstrapping a union is biased downward -- a resample with
    replacement omits ~37% of the documents, so every resampled union is smaller
    than the full-sample one and the interval does not even contain the point
    estimate. That bias is real, but it is very nearly the SAME for two corpora
    of the same size, so it cancels in the difference.

    The resample is PAIRED: slot k is drawn once and used to index both corpora,
    which is valid here because every sweep cell walks the same bundle in the
    same order with the same per-prompt seed, so slot k is the same prompt in
    both. That removes prompt-choice variance and leaves the sampler setting as
    the only difference, which is the comparison being made.

    Still does not capture seed-to-seed variation across whole runs. An interval
    excluding zero means this experiment separates the cells; it does not
    promise a rerun would reproduce the sign.

    HOW WELL THE BIAS CANCELS depends on the two corpora having similar
    document-length distributions, since that is what fixes how many documents
    a fixed word budget buys. Between sweep cells -- same bundle, same prompts,
    same length cap -- it cancels well and the interval brackets the point
    estimate closely. Between real and synthetic text it cancels poorly: real
    Balinese documents are much longer, so the two unions are built from very
    different document counts and the interval can sit a couple of points off
    the point estimate. Read cell-vs-cell intervals as calibrated and
    real-vs-synthetic ones as indicative only.
    """
    n = min(len(a_types), len(b_types))
    if n == 0 or n_boot <= 0:
        return None
    E = len(eval_types)
    d = []
    for _ in range(n_boot):
        idx = rng.choices(range(n), k=n)
        ua, ub = set(), set()
        for k in idx:
            ua |= a_types[k]
            ub |= b_types[k]
        d.append((len(ub) - len(ua)) / E)
    d.sort()
    return d[int(0.025 * len(d))], d[min(int(0.975 * len(d)), len(d) - 1)]


def score(spec: str, budget_tokens: int, eval_types: set[str],
          n_boot: int = 0, budget_docs: int = 0, sample_seed: int = 0):
    """Truncate to a budget, then measure. Returns None if the corpus is short.

    TWO BUDGET MODES, because they answer different questions and a generator
    that changes its output LENGTH separates them:
      words (default) -- vocabulary per unit of training data. This is what
        matters for a CPT mixture, where the budget is tokens.
      docs (--doc-budget) -- vocabulary per PROMPT. This is what matters for
        generation efficiency, and it is the control for a model that simply
        writes longer. CPT on Balinese tripled tokens/doc (120 -> 393 against a
        512 cap), so a word-budget gain alone cannot distinguish "knows more
        words" from "given more room to use them".
    """
    seen_types, n_tok, n_doc = set(), 0, 0
    grams, novel, n_gram = set(), 0, 0
    tail = []
    doc_types = []
    # A budget otherwise takes a PREFIX in shard order, which is not a sample:
    # generation runs are ordered (F57), and a MERGED corpus opens with whichever
    # part was concatenated first -- ban_107M's first 0.5M words are entirely its
    # local 6.7M batch, so the prefix measured one host's output and called it the
    # corpus. --sample-seed shuffles the document order first.
    src = iter_texts(spec)
    if sample_seed:
        import random as _r
        src = list(src)
        _r.Random(sample_seed).shuffle(src)
    for text in src:
        w = words(text)
        if not w:
            continue
        if budget_docs:
            if n_doc >= budget_docs:
                break
        elif n_tok + len(w) > budget_tokens:
            w = w[:budget_tokens - n_tok]
        n_doc += 1
        if n_boot:
            doc_types.append(set(w) & eval_types)
        seen_types.update(w)
        # 5-grams span the document boundary the same way packing does; carrying
        # a 4-word tail keeps the count from depending on document lengths.
        seq = tail + w
        for i in range(len(seq) - 4):
            g = tuple(seq[i:i + 5])
            n_gram += 1
            if g not in grams:
                grams.add(g)
                novel += 1
        tail = seq[-4:]
        n_tok += len(w)
        if not budget_docs and n_tok >= budget_tokens:
            break
    if budget_docs:
        if n_doc < budget_docs:
            return None
    elif n_tok < budget_tokens:
        return None
    out = {
        "docs": n_doc,
        "tokens": n_tok,
        "types": len(seen_types),
        "ttr": len(seen_types) / n_tok,
        "novel_5gram": (novel / n_gram) if n_gram else float("nan"),
        "eval_coverage": len(seen_types & eval_types) / len(eval_types),
    }
    if n_boot:
        out["_doc_types"] = doc_types
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True,
                    help="Held-out set whose vocabulary defines coverage.")
    ap.add_argument("--real", default=None,
                    help="Real corpus, scored as the reference ceiling.")
    ap.add_argument("--corpus", action="append", default=[], metavar="NAME=PATH",
                    help="Repeatable. Corpora to score.")
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 4, 8],
                    help="Token budgets in millions.")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="Bootstrap resamples for a 95%% CI on eval_coverage. "
                         "0 = off. Use it whenever cells are n=1, which is the "
                         "usual case for a sampler sweep.")
    ap.add_argument("--sample-seed", type=int, default=0,
                    help="shuffle document order with this seed before applying the "
                         "budget, so the budget is a SAMPLE and not a prefix. Required "
                         "for any merged or ordered corpus; 0 keeps the legacy prefix "
                         "behaviour so older numbers reproduce.")
    ap.add_argument("--doc-budget", type=int, default=0,
                    help="Truncate to N DOCUMENTS instead of N words. Use "
                         "alongside the word budget whenever the corpora being "
                         "compared differ in output length, to separate a "
                         "richer vocabulary from a longer one.")
    ap.add_argument("--control", default=None,
                    help="Corpus NAME to difference every other cell against. "
                         "Required for --bootstrap to report anything, since "
                         "only the DIFFERENCE is unbiased here.")
    ap.add_argument("--out", default=None, help="Write results as JSON.")
    a = ap.parse_args()
    import random
    rng = random.Random(0)

    eval_types = set()
    for t in iter_texts(a.eval):
        eval_types.update(words(t))
    print(f"eval vocabulary: {len(eval_types):,} word types from {a.eval}\n")

    targets = []
    if a.real:
        targets.append(("REAL", a.real))
    for c in a.corpus:
        name, _, path = c.partition("=")
        targets.append((name, path))

    rows = []
    for budget_m in a.budgets:
        budget = int(budget_m * 1e6)
        label = (f"{a.doc_budget:,} docs" if a.doc_budget
                 else f"{budget_m}M words")
        print(f"--- budget {label} ---")
        print(f"{'corpus':22s} {'ttr':>8s} {'novel5g':>9s} {'eval_cov':>9s} "
              f"{'types':>10s} {'docs':>8s} {'words':>10s}")
        for name, path in targets:
            try:
                r = score(path, budget, eval_types, a.bootstrap, a.doc_budget, a.sample_seed)
            except Exception as e:
                print(f"{name:22s}  FAILED {type(e).__name__}: {str(e)[:50]}")
                continue
            if r is None:
                print(f"{name:22s}  too small for this budget")
                continue
            r.update(corpus=name, path=path, budget_m=budget_m)
            rows.append(r)
            print(f"{name:22s} {r['ttr']:8.4f} {r['novel_5gram']:9.4f} "
                  f"{r['eval_coverage']:9.4f} {r['types']:10,} "
                  f"{r['docs']:8,} {r['tokens']:10,}")
        if a.bootstrap and a.control:
            ref = next((x for x in rows if x["budget_m"] == budget_m
                        and x["corpus"] == a.control), None)
            if ref is None:
                print(f"  (control {a.control!r} not scored at this budget)")
            else:
                print(f"  paired delta vs {a.control} "
                      f"(95% CI, {a.bootstrap} resamples):")
                for x in rows:
                    if x["budget_m"] != budget_m or x["corpus"] == a.control:
                        continue
                    ci = paired_coverage_delta(ref["_doc_types"],
                                               x["_doc_types"], eval_types,
                                               a.bootstrap, rng)
                    if not ci:
                        continue
                    d = x["eval_coverage"] - ref["eval_coverage"]
                    sig = "" if ci[0] <= 0 <= ci[1] else "  *"
                    x["coverage_delta"] = d
                    x["coverage_delta_ci95"] = list(ci)
                    print(f"    {x['corpus']:20s} {d:+.4f}  "
                          f"[{ci[0]:+.4f},{ci[1]:+.4f}]{sig}")
        print()

    for x in rows:
        x.pop("_doc_types", None)
    if a.out:
        Path(a.out).write_text(json.dumps(
            {"eval": a.eval, "eval_types": len(eval_types), "rows": rows},
            indent=2))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
