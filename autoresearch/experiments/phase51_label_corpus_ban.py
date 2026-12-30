#!/usr/bin/env python
"""Phase 51 (#73): label the whole Balinese synthetic pool, then cut quality strata.

WHY LABEL EVERYTHING INSTEAD OF PREDICTING. phase49 judged 1,255 documents and asked
whether cheap features could stand in for the judge on the rest. They can, but for the
wrong reason: the best free predictor is document LENGTH (|AUC| 0.621 alone, against
0.629 for all eight features together), so length accounts for ~87% of the quartile
separation. Stratifying that way builds a "high quality" arm of long documents and a
"low quality" arm of short ones, and #73's whole question is whether QUALITY matters --
handing it a length contrast instead would answer a different question badly. Judging
outright costs a few dollars at this corpus size, so the proxy is not worth its bias.

THE INSTRUMENT is phase39's certified judge, unchanged: gemini-3.7-flash, kappa 0.4588
against a human ceiling of 0.4742, zero BAD<->GOOD confusions. phase50 re-validated it
on held-out items (paired kappa 0.521) and measured its bias: it under-calls acceptable
by about 4.5pp relative to the annotators. The rubric string here is byte-identical to
phase39's; editing it would void that calibration.

THREE CONFOUNDS THE STRATA ARE BUILT TO AVOID. Any of them would let #73 "find" a
quality effect that is really something else:

  1. LENGTH.  phase49 measured the correlation directly -- acceptable documents run a
     median 70 words against BAD's 62. Left alone, HIGH would simply be the longer
     half. The builder matches the two strata length-bin by length-bin.
  2. ARM.     The pool is 68% Arm A and 32% Arm B, and the arms are different
     generation mechanisms with different quality. Unbalanced strata would confound
     quality with mechanism. The builder matches arm composition within each bin too.
  3. TOKENS.  Training cells must be matched on total tokens, not document count,
     or the comparison is a data-scaling result wearing a quality costume.

DUPLICATES, FOUND WHILE SIZING THIS. The 20 generation shards hold 48,902 passing
records but only 30,355 distinct texts -- 38% are byte-identical repeats, mostly
gen_ban_A_1m against the gen_ban_A_scale1m_* shards. They are deduplicated here before
anything is judged (paying twice for the same text is pure waste), and the count is
reported because any earlier Balinese corpus built by concatenating these files
inherited that duplication as unintended repetition.

MODES, so that no analysis change ever costs money twice:
    --label   judge unlabelled documents, appending to a resumable cache
    --build   cut the strata from whatever is already cached, spending nothing
"""
import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

import llm_client  # noqa: E402
from llm_client import get_client, chat  # noqa: E402

JUDGE = "google/gemini-3.7-flash"
BASE_URL = "https://openrouter.ai/api/v1"
SHARDS = str(ROOT / "autoresearch/exp/cache/gen_ban_*.jsonl")
CACHE = ROOT / "autoresearch/experiments/results/phase51_labels_ban.jsonl"
OUT = ROOT / "autoresearch/experiments/results/phase51_quality_strata_ban.json"
STRATA_DIR = ROOT / "autoresearch/exp/cache/phase51_strata_ban"
LEVELS = ["BAD", "OK", "GOOD"]

# phase39's rubric, verbatim. Do not edit -- kappa 0.4588 is a property of this string.
SYSTEM = """You are a strict evaluator of Balinese text quality. You will be shown an
Indonesian source sentence and a Balinese text that was machine-generated from it.

Rate the Balinese text on exactly this three-level scale, which mirrors what native
annotators were asked:

  GOOD - natural, idiomatic Balinese. A native speaker would change nothing.
  OK   - understandable and usable Balinese, but a native speaker would replace some
         individual words. This includes text that is grammatically fine but uses the
         wrong SPEECH LEVEL (familiar/ngoko forms where the polite/krama form belongs,
         e.g. using a low-register pronoun or verb), and text with a few Indonesian
         words left untranslated.
  BAD  - not usable. Mostly Indonesian left untranslated, invented word forms that are
         not Balinese, or so garbled that fixing individual words would not save it.

Judge the LANGUAGE, not the factual content, and not the length. The two most common
real defects are (1) wrong speech level and (2) untranslated Indonesian carry-over --
weigh those, but note that a couple of wrong words is OK, not BAD.

Reply with ONLY a JSON object, no other text:
{"level": "GOOD" | "OK" | "BAD", "acceptable": true | false, "reason": "<=15 words"}

"acceptable" means the text clears a minimum usability bar: true for GOOD and OK,
false for BAD."""


class Budget:
    def __init__(self, cap, pp, pc):
        self.cap, self.pp, self.pc = cap, pp, pc
        self.spent, self.n, self._l = 0.0, 0, threading.Lock()

    def add(self, r):
        u = r.get("usage") or {}
        with self._l:
            self.n += 1
            self.spent += (int(u.get("prompt_tokens") or 0) * self.pp
                           + int(u.get("completion_tokens") or 0) * self.pc)

    def exceeded(self):
        with self._l:
            return self.spent >= self.cap


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - m) / d, 4), round((c + m) / d, 4))


def parse_reply(txt):
    m = re.search(r"\{.*?\}", txt or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    lv = str(d.get("level", "")).strip().upper()
    return {"level": lv if lv in LEVELS else None,
            "acceptable": bool(d.get("acceptable"))}


def load_pool():
    """Every passing generation, deduplicated by exact text."""
    seen, dups, shards = {}, 0, Counter()
    for f in sorted(glob.glob(SHARDS)):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            t = (r.get("text") or "").strip()
            if not t or not r.get("passed"):
                continue
            h = hashlib.sha1(t.encode()).hexdigest()
            if h in seen:
                dups += 1
                continue
            seen[h] = {"id": "it_" + h[:16], "text": t,
                       "src": r.get("exemplar") or "", "arm": r.get("arm") or "?",
                       "n_words": len(t.split()),
                       "s_lexicon": float(r.get("s_lexicon") or 0.0),
                       "seed": int(h[:8], 16) % (2 ** 31)}
            shards[Path(f).name] += 1
    return list(seen.values()), dups, shards


def load_cache():
    if not CACHE.exists():
        return {}
    out = {}
    for line in CACHE.open(encoding="utf-8"):
        try:
            v = json.loads(line)
        except Exception:
            continue
        if v.get("level"):
            out[v["id"]] = v
    return out


def judge_one(client, item, budget, max_tokens, tries=5):
    if budget.exceeded():
        return None
    user = (f"Indonesian source:\n{item['src'][:2500]}\n\n"
            f"Balinese text to rate:\n{item['text'][:2500]}\n\nRate it.")
    for attempt in range(tries):
        try:
            r = chat(client, SYSTEM, user, seed=item["seed"], model=JUDGE,
                     max_tokens=max_tokens, temperature=0.0)
            break
        except Exception as e:
            rate = "429" in str(e) or "RateLimit" in type(e).__name__
            if not rate or attempt == tries - 1:
                return {"id": item["id"], "error": f"{type(e).__name__}: {e}"}
            time.sleep(min(30.0, 2.0 * (2 ** attempt)) * (0.5 + random.random()))
    budget.add(r)
    p = parse_reply(r.get("content") or "")
    if not p or not p["level"]:
        return {"id": item["id"], "error": "UNPARSED"}
    return {"id": item["id"], "arm": item["arm"], "n_words": item["n_words"],
            "s_lexicon": item["s_lexicon"], **p}


def build_strata(pool, labels, tol=0.02):
    """Cut HIGH (acceptable) and LOW (BAD) corpora matched on length AND arm.

    Matching is done inside (length-decile x arm) cells: for each cell, take the same
    number of documents from each side, which forces the two strata to share a length
    distribution and an arm mix by construction rather than by hoping. Then trim the
    larger side token-wise so the budgets match too.
    """
    by_id = {p["id"]: p for p in pool}
    rows = [{**by_id[i], **v} for i, v in labels.items() if i in by_id]
    if not rows:
        return None
    ws = sorted(r["n_words"] for r in rows)
    edges = [ws[int(len(ws) * k / 10)] for k in range(1, 10)]

    def dec(w):
        return sum(1 for e in edges if w >= e)

    cells = defaultdict(lambda: {"hi": [], "lo": []})
    for r in rows:
        cells[(dec(r["n_words"]), r["arm"])]["hi" if r["acceptable"] else "lo"].append(r)
    rng = random.Random(5151)
    hi, lo = [], []
    for key, c in sorted(cells.items()):
        n = min(len(c["hi"]), len(c["lo"]))
        if not n:
            continue
        hi += rng.sample(c["hi"], n)
        lo += rng.sample(c["lo"], n)
    # token-match by trimming the heavier side one document at a time
    def words(g):
        return sum(r["n_words"] for r in g)
    rng.shuffle(hi)
    rng.shuffle(lo)
    while abs(words(hi) - words(lo)) / max(1, max(words(hi), words(lo))) > tol:
        (hi if words(hi) > words(lo) else lo).pop()
    return {"hi": hi, "lo": lo, "decile_edges": edges,
            "n_cells_used": sum(1 for c in cells.values() if c["hi"] and c["lo"])}


def describe(g):
    return {"docs": len(g), "words": sum(r["n_words"] for r in g),
            "median_words": statistics.median([r["n_words"] for r in g]) if g else None,
            "mean_words": round(statistics.mean([r["n_words"] for r in g]), 2) if g else None,
            "arm_mix": dict(Counter(r["arm"] for r in g)),
            "levels": dict(Counter(r["level"] for r in g)),
            "mean_s_lexicon": round(statistics.mean([r["s_lexicon"] for r in g]), 4) if g else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", action="store_true", help="judge unlabelled docs")
    ap.add_argument("--build", action="store_true", help="cut strata, spend nothing")
    ap.add_argument("--limit", type=int, default=0, help="cap docs judged this run")
    ap.add_argument("--budget", type=float, default=4.50)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--price", default="0.10,0.40")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    pp, pc = [float(x) * 1e-6 for x in args.price.split(",")]

    pool, dups, shards = load_pool()
    labels = load_cache()
    todo = [p for p in pool if p["id"] not in labels]
    print(f"pool: {len(pool)} unique passing docs across {len(shards)} shards "
          f"({dups} exact duplicates dropped, "
          f"{100*dups/(len(pool)+dups):.1f}% of raw records)")
    print(f"words {sum(p['n_words'] for p in pool):,}  arms "
          f"{dict(Counter(p['arm'] for p in pool))}")
    print(f"already labelled {len(labels)}, to judge {len(todo)}")
    if args.limit:
        todo = todo[:args.limit]
        print(f"  --limit {args.limit}: judging {len(todo)} this run")
    est = len(todo) * (1400 * pp + 80 * pc)
    print(f"rough cost estimate ${est:.2f}, hard cap ${args.budget:.2f}")
    if args.dry_run:
        print("\n--- rubric ---\n" + SYSTEM[:400])
        return

    if args.label and todo:
        if not os.environ.get("AUTORESEARCH_LLM_API_KEY", "").startswith("sk-"):
            key = os.environ.get("OPENROUTER_API_KEY", "")
            if not key:
                for line in (ROOT / ".env").read_text().splitlines():
                    if line.strip().startswith("OPENROUTER_API_KEY="):
                        key = line.split("=", 1)[1].strip()
                        break
            if not key:
                raise SystemExit("ERROR: no OPENROUTER_API_KEY")
            os.environ["AUTORESEARCH_LLM_API_KEY"] = key
        llm_client.LOCAL_API_KEY = os.environ["AUTORESEARCH_LLM_API_KEY"]
        os.environ.pop("AUTORESEARCH_LLM_PROVIDERS", None)
        llm_client.HOSTED_PROVIDERS = []
        os.environ.setdefault("AUTORESEARCH_LLM_REASONING", "low")

        budget = Budget(args.budget, pp, pc)
        client = get_client(BASE_URL)
        errs = 0
        # Append as results arrive: a killed run keeps everything it paid for.
        with open(CACHE, "a", encoding="utf-8") as fh, \
                cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(judge_one, client, it, budget, args.max_tokens)
                    for it in todo]
            for n, f in enumerate(cf.as_completed(futs), 1):
                v = f.result()
                if not v:
                    continue
                if v.get("error"):
                    errs += 1
                else:
                    fh.write(json.dumps(v, ensure_ascii=False) + "\n")
                if n % 500 == 0:
                    fh.flush()
                    print(f"  {n}/{len(todo)}  spent ${budget.spent:.3f}  "
                          f"errors {errs}", flush=True)
        print(f"\nlabelled this run: {budget.n}, errors {errs}, "
              f"spend ${budget.spent:.4f}")
        labels = load_cache()

    if not (args.build or args.label):
        print("\nnothing to do -- pass --label and/or --build")
        return

    n_acc = sum(1 for v in labels.values() if v["acceptable"])
    lo_, hi_ = wilson(n_acc, len(labels))
    res = {"exp": "phase51_label_corpus_ban", "judge": JUDGE,
           "calibration": {"source": "phase39/#71, re-validated phase50",
                           "kappa": 0.4588, "human_ceiling": 0.4742,
                           "paired_kappa_heldout": 0.5212,
                           "under_calls_acceptable_by": 0.045},
           "pool": {"unique_docs": len(pool), "duplicates_dropped": dups,
                    "words": sum(p["n_words"] for p in pool),
                    "arms": dict(Counter(p["arm"] for p in pool))},
           "labelled": {"n": len(labels), "acceptable": n_acc,
                        "acceptable_rate": round(n_acc / len(labels), 4) if labels else None,
                        "wilson95": [lo_, hi_],
                        "distribution": dict(Counter(v["level"] for v in labels.values())),
                        "by_arm": {a: round(
                            sum(1 for v in labels.values() if v.get("arm") == a and v["acceptable"])
                            / max(1, sum(1 for v in labels.values() if v.get("arm") == a)), 4)
                            for a in sorted({v.get("arm") for v in labels.values()})}}}

    st = build_strata(pool, labels)
    if st:
        res["strata"] = {"HIGH": describe(st["hi"]), "LOW": describe(st["lo"]),
                         "matched_cells": st["n_cells_used"],
                         "decile_edges": st["decile_edges"]}
        STRATA_DIR.mkdir(parents=True, exist_ok=True)
        for name, g in (("high", st["hi"]), ("low", st["lo"])):
            with open(STRATA_DIR / f"{name}.jsonl", "w", encoding="utf-8") as fh:
                for r in g:
                    fh.write(json.dumps({"text": r["text"], "level": r["level"],
                                         "arm": r["arm"]}, ensure_ascii=False) + "\n")
        res["strata"]["written_to"] = str(STRATA_DIR)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    l = res["labelled"]
    print(f"\nLABELLED {l['n']}/{len(pool)} docs")
    print(f"  acceptable {l['acceptable_rate']:.1%}  95% CI {l['wilson95']}")
    print(f"  distribution {l['distribution']}")
    print(f"  acceptable rate by arm {l['by_arm']}")
    if st:
        h, lw = res["strata"]["HIGH"], res["strata"]["LOW"]
        print(f"\nSTRATA (matched inside {res['strata']['matched_cells']} "
              f"length-decile x arm cells)")
        print(f"  {'':6s} {'docs':>7s} {'words':>9s} {'med w':>6s} {'arms':>22s} "
              f"{'s_lex':>6s}  levels")
        for nm, g in (("HIGH", h), ("LOW", lw)):
            print(f"  {nm:6s} {g['docs']:>7d} {g['words']:>9,d} "
                  f"{g['median_words']:>6.0f} {str(g['arm_mix']):>22s} "
                  f"{g['mean_s_lexicon']:>6.3f}  {g['levels']}")
        d = abs(h["words"] - lw["words"]) / max(h["words"], lw["words"])
        print(f"  token mismatch {d:.2%}, median-word gap "
              f"{abs(h['median_words']-lw['median_words']):.0f}")
        print(f"  NOTE mean s_lexicon HIGH {h['mean_s_lexicon']} vs LOW "
              f"{lw['mean_s_lexicon']} -- if these are equal or inverted, the "
              f"production\n       filter genuinely cannot see this contrast, which "
              f"is the point of the experiment.")
    print(f"\nwrote {OUT}")
    print("PHASE51 COMPLETE")


if __name__ == "__main__":
    main()
