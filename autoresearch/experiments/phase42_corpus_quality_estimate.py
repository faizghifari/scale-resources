#!/usr/bin/env python
"""Phase 42 (#25): put a human-anchored quality number on the Arm C corpus.

Phase 39 certified google/gemini-3.7-flash against the Balinese gold set: kappa 0.4588
against a human ceiling of 0.4742, with zero BAD<->GOOD confusions, matching the
annotators. That is the instrument. This applies it at scale, which is what makes it
a replacement for human QC that cannot be done on 1.5M documents.

TWO STAGES, because the calibration was on BALINESE and the corpus is CIREBONESE.

  STAGE 1 -- TRANSFER CHECK. Re-judge the 300 annotated CIREBONESE samples. Their
  categorical labels are near-degenerate (295/300 acceptable-or-better, kappa about 0)
  so they cannot validate a 3-way judge -- but the BINARY acceptable rate is a real,
  checkable number, and the user's point stands that the concentration partly reflects
  Cirebonese genuinely being a Javanese variety with wide regional variation. If the
  judge reproduces ~98% acceptable on these, the Balinese-calibrated instrument
  transfers. If it says 60%, it does not, and stage 2 is uninterpretable.

  STAGE 2 -- CORPUS ESTIMATE. Judge a random sample of the actual trained Arm C
  corpus and report the acceptable rate with a Wilson interval.

WHY BOTH ARE NEEDED. Stage 2 alone would produce a confident number with no evidence
the instrument means anything on this language or this text length. Stage 1 alone
says nothing about the corpus. The pair is the argument.

TWO GAPS THAT REMAIN AND MUST BE STATED WITH ANY NUMBER FROM THIS:
  1. LENGTH. The annotated items are sentence-length (median 33 words); the corpus is
     document-length (median 316). Stage 1 checks language transfer, NOT length
     transfer. A judge that handles short items may behave differently on long ones.
  2. RECALL. Phase 39 measured the judge's BAD recall at 0.637 with 40 false alarms.
     So the raw acceptable rate is biased; the confusion matrix from phase 39 is used
     to report a corrected estimate alongside the raw one, and neither should be
     quoted as a per-document guarantee.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

import llm_client  # noqa: E402
from llm_client import get_client, chat  # noqa: E402

JUDGE = "google/gemini-3.7-flash"
BASE_URL = "https://openrouter.ai/api/v1"
ARMC = ROOT / "dataset/synthetic_gen_parallel_clean"
GOLD = ROOT / "dataset/annotation/cbn_sample_300"
OUT = ROOT / "autoresearch/experiments/results/phase42_corpus_quality.json"
RAW = ROOT / "autoresearch/experiments/results/phase42_corpus_quality_raw.jsonl"
LEVELS = ["BAD", "OK", "GOOD"]

SYSTEM = """You are a strict evaluator of Cirebonese (Basa Cirebonan) text quality. You
will be shown an Indonesian source text and a Cirebonese text generated from it.

Rate the Cirebonese on exactly this three-level scale, mirroring what native
annotators were asked:

  GOOD - natural, idiomatic Cirebonese. A native speaker would change nothing.
  OK   - understandable and usable Cirebonese, but a native speaker would replace some
         individual words. This INCLUDES text that is grammatically fine but uses the
         wrong SPEECH LEVEL (familiar/ngoko forms such as wong, bisa, reang, uwis where
         the polite/krama form tiang, saged, kula, sampun belongs), and text with a few
         Indonesian words left untranslated.
  BAD  - not usable. Mostly Indonesian left untranslated, invented word forms that are
         not Cirebonese, or so garbled that fixing individual words would not save it.

Cirebonese is a Javanese variety with real regional variation, and it shares much
vocabulary with Javanese, Sundanese and Indonesian. Shared vocabulary is NOT by itself
an error. Judge whether a Cirebonese speaker would accept the text, not whether it
matches one particular regional standard.

Judge the LANGUAGE, not factual content, and not length.

Reply with ONLY a JSON object, no other text:
{"level": "GOOD" | "OK" | "BAD", "acceptable": true | false, "reason": "<=15 words"}

"acceptable" is true for GOOD and OK, false for BAD."""


class Budget:
    def __init__(self, cap, pp, pc):
        self.cap, self.pp, self.pc = cap, pp, pc
        self.spent, self._l = 0.0, threading.Lock()

    def add(self, r):
        u = r.get("usage") or {}
        with self._l:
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


def judge_one(client, item, budget, max_tokens):
    if budget.exceeded():
        return None
    user = (f"Indonesian source:\n{item['src'][:3000]}\n\n"
            f"Cirebonese text to rate:\n{item['hyp'][:3000]}\n\nRate it.")
    try:
        r = chat(client, SYSTEM, user, seed=item["seed"], model=JUDGE,
                 max_tokens=max_tokens, temperature=0.0)
    except Exception as e:
        return {"id": item["id"], "stage": item["stage"],
                "error": f"{type(e).__name__}: {e}"}
    budget.add(r)
    p = parse_reply(r.get("content") or "")
    return {"id": item["id"], "stage": item["stage"], "words": item["words"],
            "finish": r.get("finish_reason"),
            **(p or {"level": None, "acceptable": None})}


def mk(stage, src, hyp):
    h = hashlib.sha1((stage + hyp).encode()).hexdigest()
    return {"id": "it_" + h[:16], "stage": stage, "src": src, "hyp": hyp,
            "words": len(hyp.split()), "seed": int(h[:8], 16) % (2 ** 31)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-n", type=int, default=1000)
    ap.add_argument("--budget", type=float, default=2.00)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--price", default="0.10,0.40")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    pp, pc = [float(x) * 1e-6 for x in args.price.split(",")]

    from datasets import load_from_disk
    gold = load_from_disk(str(GOLD))
    items = [mk("transfer", s, h) for s, h in zip(gold["indonesian"], gold["cirebonese"])]
    human_acc = sum(1 for v in gold["valid_percentage"] if v is not None) and None

    c = load_from_disk(str(ARMC))["clean_v1"]
    rng = random.Random(4242)
    idx = rng.sample(range(len(c)), args.corpus_n)
    sub = c.select(sorted(idx))
    items += [mk("corpus", s, h) for s, h in zip(sub["indonesian"], sub["cirebonese"])]

    print(f"stage1 transfer items {len(gold)}, stage2 corpus items {args.corpus_n}")
    print(f"total requests {len(items)}")
    est = len(items) * (900 * pp + 60 * pc)
    print(f"rough cost ${est:.3f}, cap ${args.budget:.2f}")
    if args.dry_run:
        print("\n" + SYSTEM)
        return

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
    rows = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(judge_one, client, it, budget, args.max_tokens) for it in items]
        for n, f in enumerate(cf.as_completed(futs), 1):
            v = f.result()
            if v:
                rows.append(v)
            if n % 100 == 0:
                print(f"  {n}/{len(items)}  spent ${budget.spent:.4f}", flush=True)
    with open(RAW, "w", encoding="utf-8") as fh:
        for v in rows:
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")

    res = {"exp": "phase42_corpus_quality", "judge": JUDGE,
           "spend_usd": round(budget.spent, 4),
           "calibration": {"source": "phase39 (Balinese gold)",
                           "kappa": 0.4588, "human_ceiling": 0.4742,
                           "bad_recall": 0.637, "false_alarms": 40, "gold_bad": 91},
           "human_reference_cirebonese_acceptable": 295 / 300}
    for stage in ("transfer", "corpus"):
        rs = [v for v in rows if v.get("stage") == stage and not v.get("error")]
        ok = [v for v in rs if v.get("level")]
        if not ok:
            res[stage] = {"n": len(rs), "parsed": 0}
            continue
        acc = sum(1 for v in ok if v["acceptable"])
        lo, hi = wilson(acc, len(ok))
        res[stage] = {
            "n": len(rs), "parsed": len(ok), "unparsed": len(rs) - len(ok),
            "acceptable": acc, "acceptable_rate": round(acc / len(ok), 4),
            "wilson95": [lo, hi],
            "distribution": dict(Counter(v["level"] for v in ok)),
            "median_words": sorted(v["words"] for v in ok)[len(ok) // 2],
        }
    # Correct the corpus rate for the judge's measured error profile.
    cor = res.get("corpus", {})
    if cor.get("parsed"):
        r_bad = 1 - cor["acceptable_rate"]
        recall, fa_rate = 0.637, 40 / (300 - 91)
        denom = recall - fa_rate
        if denom > 0:
            true_bad = max(0.0, min(1.0, (r_bad - fa_rate) / denom))
            res["corpus"]["corrected_bad_rate"] = round(true_bad, 4)
            res["corpus"]["corrected_acceptable_rate"] = round(1 - true_bad, 4)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\nspend ${budget.spent:.4f}")
    for stage in ("transfer", "corpus"):
        s = res.get(stage, {})
        if not s.get("parsed"):
            print(f"{stage}: {s}")
            continue
        print(f"\n{stage}: n={s['parsed']} median_words={s['median_words']}")
        print(f"  acceptable {s['acceptable_rate']:.1%}  95% CI {s['wilson95']}")
        print(f"  distribution {s['distribution']}")
    print(f"\nhuman reference on the annotated Cirebonese: "
          f"{res['human_reference_cirebonese_acceptable']:.1%} acceptable")
    if res.get("corpus", {}).get("corrected_acceptable_rate") is not None:
        print(f"corpus acceptable, corrected for judge error profile: "
              f"{res['corpus']['corrected_acceptable_rate']:.1%}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
