#!/usr/bin/env python
"""Phase 39 (#71): certify an LLM judge against the human annotators.

THE PROBLEM. Corpus-scale human QC is impossible -- 1.5M documents. But humans have
already judged 600, and #25 showed the automated gate we HAVE been trusting
(s_lexicon + GlotLID) does not track human judgement at all: r about 0.12-0.17, and
on Balinese it ranks BAD text ABOVE GOOD. So the programme currently has no
validated quality instrument.

THE MOVE. Prove a cheap judge reproduces the humans on the 600 they already did,
then run the judge over a large random sample of the corpus and report quality with
a human-anchored error bar.

WHY BALINESE. It is the only usable gold set: kappa 0.474 between annotators, labels
spread BAD 91 / OK 145 / GOOD 64, and zero BAD<->GOOD confusions. The Cirebonese
sheet puts 295/300 at acceptable-or-better, which is NOT simply a defect -- it partly
reflects that Cirebonese is a Javanese variety with real regional variation, so a wide
band of output is legitimately acceptable. But a set with 5 negatives cannot validate
a judge: one that always says "acceptable" would score 98%. Balinese supplies the
negatives needed to learn the boundary.

THE BAR IS "ACCEPTABLE", NOT "EXCELLENT" (user direction). This project trains a small
model for a language with very little natural data, leaning on synthetic. Acceptable
is the minimum viable target and the right thing to optimise for. So the headline
metric is the BINARY decision -- does this clear the acceptable bar -- and the
statistic that matters is recall on the rare failures, not overall accuracy.

THE RUBRIC MUST ASK ABOUT REGISTER. #72 found the dominant human-corrected error is
speech level (ngoko vs krama), not mistranslation: wong->tiang, bisa->saged,
reang->kula. A judge asked only "is this good Balinese?" will miss it entirely,
because every offending word IS valid Balinese. Register and untranslated-Indonesian
carry-over are therefore named explicitly in the rubric, since those are the two
failure modes the humans actually penalise.

INSTRUMENT DEFECT INHERITED FROM PHASE 09, FIXED HERE. phase09 called with
max_tokens=200 and lost 61 replies to mid-token truncation, because on OpenRouter
reasoning tokens are billed against the same completion budget as content. This uses
max_tokens=800 and records finish_reason so truncation is visible rather than silent.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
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

ANN = ROOT / "dataset/annotation/Balinese Quality Check - Annotation Sheets - ban.csv"
OUT = ROOT / "autoresearch/experiments/results/phase39_judge_calibration.json"
RAW = ROOT / "autoresearch/experiments/results/phase39_judge_calibration_raw.jsonl"
BASE_URL = "https://openrouter.ai/api/v1"

LEVELS = ["BAD", "OK", "GOOD"]
SHORT = {
    "Sangat Baik, tidak memerlukan perubahan apapun": "GOOD",
    "Dapat Diterima, tetapi butuh diperbaiki dengan penggantian beberapa kata-per-kata": "OK",
    "Buruk, tidak dapat diperbaiki kecuali dengan merubah seluruh teks": "BAD",
}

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
    def __init__(self, cap):
        self.cap, self.spent, self._l = cap, 0.0, threading.Lock()
        self.p = self.c = 0

    def add(self, r, pp, pc):
        u = r.get("usage") or {}
        with self._l:
            self.p += int(u.get("prompt_tokens") or 0)
            self.c += int(u.get("completion_tokens") or 0)
            self.spent += (int(u.get("prompt_tokens") or 0) * pp
                           + int(u.get("completion_tokens") or 0) * pc)

    def exceeded(self):
        with self._l:
            return self.spent >= self.cap


def parse_reply(txt):
    if not txt:
        return None
    m = re.search(r"\{.*?\}", txt, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    lv = str(d.get("level", "")).strip().upper()
    return {"level": lv if lv in LEVELS else None,
            "acceptable": bool(d.get("acceptable")),
            "reason": str(d.get("reason", ""))[:120]}


def kappa(a, b, cats):
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for x, y in pairs if x == y) / n
    pe = sum((sum(1 for x, _ in pairs if x == k) / n)
             * (sum(1 for _, y in pairs if y == k) / n) for k in cats)
    return round((po - pe) / (1 - pe), 4) if pe != 1 else None


def judge_one(client, model, row, budget, pp, pc, max_tokens):
    if budget.exceeded():
        return None
    user = (f"Indonesian source:\n{row['src']}\n\n"
            f"Balinese text to rate:\n{row['hyp']}\n\nRate it.")
    try:
        r = chat(client, SYSTEM, user, seed=row["seed"], model=model,
                 max_tokens=max_tokens, temperature=0.0)
    except Exception as e:
        return {"id": row["id"], "model": model, "error": f"{type(e).__name__}: {e}"}
    budget.add(r, pp, pc)
    p = parse_reply(r.get("content") or "")
    return {"id": row["id"], "model": model, "human": row["human"],
            "ant01": row["ant01"], "ant02": row["ant02"],
            "finish": r.get("finish_reason"),
            "raw": (r.get("content") or "")[:200],
            **(p or {"level": None, "acceptable": None, "reason": "UNPARSED"})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="google/gemini-3-7-flash,openai/gpt-5-6-luna-pro")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--budget", type=float, default=1.00)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--price", default="0.10,0.40", help="$/M prompt,completion (reporting only)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    pp, pc = [float(x) * 1e-6 for x in args.price.split(",")]

    d = pd.read_csv(ANN)
    d = d.dropna(subset=["QC Verdict", "Teks Sintetis Awal", "Teks Referensi"])
    rows = []
    for _, r in d.head(args.n).iterrows():
        hyp = str(r["Teks Sintetis Awal"])
        rows.append({
            "id": "it_" + hashlib.sha1(hyp.encode()).hexdigest()[:16],
            "src": str(r["Teks Referensi"]), "hyp": hyp,
            "human": SHORT.get(r["QC Verdict"]),
            "ant01": SHORT.get(r.get("ANT01 QC")), "ant02": SHORT.get(r.get("ANT02 QC")),
            "seed": int(hashlib.sha1(hyp.encode()).hexdigest()[:8], 16) % (2 ** 31),
        })
    rows = [r for r in rows if r["human"]]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"items {len(rows)}, models {models}, requests {len(rows)*len(models)}")
    print("human consensus:", dict(Counter(r["human"] for r in rows)))
    hk = kappa([r["ant01"] for r in rows], [r["ant02"] for r in rows], LEVELS)
    print(f"HUMAN CEILING: annotator-vs-annotator kappa = {hk}")
    est = len(rows) * len(models) * (700 * pp + 120 * pc)
    print(f"rough cost estimate ${est:.3f}, cap ${args.budget:.2f}")
    if args.dry_run:
        print("\n--- system prompt ---\n" + SYSTEM)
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
    # The gpt-oss provider pin returns no endpoints for Gemini/OpenAI routes.
    os.environ.pop("AUTORESEARCH_LLM_PROVIDERS", None)
    llm_client.HOSTED_PROVIDERS = []
    os.environ.setdefault("AUTORESEARCH_LLM_REASONING", "low")

    budget = Budget(args.budget)
    client = get_client(BASE_URL)
    out = []
    plan = [(m, r) for m in models for r in rows]
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(judge_one, client, m, r, budget, pp, pc, args.max_tokens)
                for m, r in plan]
        for n, f in enumerate(cf.as_completed(futs), 1):
            v = f.result()
            if v:
                out.append(v)
            if n % 50 == 0:
                print(f"  {n}/{len(plan)}  spent ${budget.spent:.4f}", flush=True)
    with open(RAW, "w", encoding="utf-8") as fh:
        for v in out:
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")

    res = {"exp": "phase39_judge_calibration", "gold": "balinese_300",
           "human_ceiling_kappa": hk, "spend_usd": round(budget.spent, 4),
           "n_items": len(rows), "models": {}}
    for m in models:
        rs = [v for v in out if v["model"] == m and not v.get("error")]
        parsed = [v for v in rs if v.get("level")]
        if not parsed:
            res["models"][m] = {"n": len(rs), "parsed": 0, "note": "all unparsed"}
            continue
        jl = [v["level"] for v in parsed]
        hl = [v["human"] for v in parsed]
        # binary: does it clear the acceptable bar
        jb = ["ACC" if v["acceptable"] else "NO" for v in parsed]
        hb = ["ACC" if v["human"] in ("GOOD", "OK") else "NO" for v in parsed]
        tp = sum(1 for x, y in zip(jb, hb) if x == "NO" and y == "NO")
        fn = sum(1 for x, y in zip(jb, hb) if x == "ACC" and y == "NO")
        fp = sum(1 for x, y in zip(jb, hb) if x == "NO" and y == "ACC")
        bad_gold = sum(1 for y in hb if y == "NO")
        conf = Counter((h, j) for h, j in zip(hl, jl))
        res["models"][m] = {
            "n": len(rs), "parsed": len(parsed),
            "unparsed": len(rs) - len(parsed),
            "truncated": sum(1 for v in rs if v.get("finish") == "length"),
            "kappa_vs_consensus": kappa(jl, hl, LEVELS),
            "kappa_vs_ant01": kappa(jl, [v["ant01"] for v in parsed], LEVELS),
            "kappa_vs_ant02": kappa(jl, [v["ant02"] for v in parsed], LEVELS),
            "exact_agreement": round(sum(1 for x, y in zip(jl, hl) if x == y) / len(parsed), 4),
            "bad_recall": round(tp / bad_gold, 4) if bad_gold else None,
            "bad_missed": fn, "false_alarms": fp, "gold_bad": bad_gold,
            "bad_good_confusions": conf[("BAD", "GOOD")] + conf[("GOOD", "BAD")],
            "judge_distribution": dict(Counter(jl)),
            "confusion": {f"{h}->{j}": c for (h, j), c in sorted(conf.items())},
        }
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\nspend ${budget.spent:.4f}   HUMAN CEILING kappa {hk}")
    for m, v in res["models"].items():
        if not v.get("parsed"):
            print(f"{m}: {v}")
            continue
        print(f"\n{m}")
        print(f"  parsed {v['parsed']}/{v['n']}  unparsed {v['unparsed']}  truncated {v['truncated']}")
        print(f"  kappa vs consensus {v['kappa_vs_consensus']}  (human ceiling {hk})")
        print(f"  exact agreement {v['exact_agreement']:.1%}")
        print(f"  BAD recall {v['bad_recall']}  missed {v['bad_missed']}/{v['gold_bad']}"
              f"  false alarms {v['false_alarms']}")
        print(f"  BAD<->GOOD confusions {v['bad_good_confusions']} (humans: 0)")
        print(f"  judge distribution {v['judge_distribution']}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
