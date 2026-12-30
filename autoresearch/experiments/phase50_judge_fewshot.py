#!/usr/bin/env python
"""Phase 50 (#25, last option): can FEW-SHOT examples give us a Cirebonese judge?

WHERE #25 STANDS. phase39 certified gemini-3.7-flash on Balinese -- kappa 0.4588
against a human ceiling of 0.4742, zero BAD<->GOOD confusions. phase42 tried to carry
that instrument to Cirebonese and it broke: the judge called 56.0% of the annotated
sample acceptable where the annotators called essentially all of it acceptable. The
obvious repair -- move the threshold -- was then ruled out, because the judge's
ORDERING of those items against the human scores came back at Spearman 0.037. You
cannot recalibrate a ranking that carries no signal.

Prompting is the only lever left, and this is its test.

WHY IT MIGHT WORK WHERE THRESHOLDING COULD NOT. The failure is plausibly a definition
mismatch rather than blindness. Cirebonese is a Javanese variety with wide regional
variation, and the user's standing direction is that "acceptable" is the target bar,
not native-perfect. A judge reading a written rubric has to guess where that bar sits
and evidently guesses far too high. Examples move a bar in a way that adjectives do
not: showing it nine texts real annotators accepted defines "acceptable" by ostension.
That is a different mechanism from re-scoring a broken ranking, which is why this is
worth one more run rather than a repeat of phase42.

THE TRAP, AND THE CONTROL THAT CATCHES IT.
Raising the acceptable rate is trivially easy. A judge that has learned "say yes"
scores 100% on a gold set that is ~100% acceptable, and it would be worthless. So
the same intervention runs on BALINESE, where the gold set has 91 real BAD items,
and the run only counts if discrimination survives there:

    Cirebonese arm   does acceptable rate move toward the human ~100%?
    Balinese arm     do kappa (0.4588) and BAD recall (0.637) HOLD?

Pass requires both. A Cirebonese arm that succeeds while the Balinese arm collapses
means we built a yes-machine, and that is a failure reported as a failure.

BOTH ARMS RUN ZERO-SHOT TOO, ON THE IDENTICAL HELD-OUT SPLIT. phase39 and phase42
scored all 300 items; removing the shot items changes the denominator, so their
numbers are not exactly comparable to a held-out run. The zero-shot arm here is the
control that makes the delta attributable to the examples and nothing else.

LEAKAGE. Shots are drawn first and removed from evaluation. The BAD shots on the
Cirebonese side come from individual annotators (ANT01/ANT02), because the Cirebonese
CONSENSUS verdict contains no BAD at all -- that absence is the whole problem, and it
is flagged in the output rather than papered over.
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
import time
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

import llm_client  # noqa: E402
from llm_client import get_client, chat  # noqa: E402

JUDGE = "google/gemini-3.7-flash"
BASE_URL = "https://openrouter.ai/api/v1"
OUT = ROOT / "autoresearch/experiments/results/phase50_judge_fewshot.json"
RAW = ROOT / "autoresearch/experiments/results/phase50_judge_fewshot_raw.jsonl"
LEVELS = ["BAD", "OK", "GOOD"]

SHORT = {
    "Sangat Baik, tidak memerlukan perubahan apapun": "GOOD",
    "Dapat Diterima, tetapi butuh diperbaiki dengan penggantian beberapa kata-per-kata": "OK",
    "Buruk, tidak dapat diperbaiki kecuali dengan merubah seluruh teks": "BAD",
}

LANGS = {
    "cirebonese": {
        "csv": ROOT / "dataset/annotation/Cirebonese Quality Check - Annotation Sheets - cbn.csv",
        "name": "Cirebonese (Basa Cirebonan)",
        "extra": ("Cirebonese is a Javanese variety with real regional variation, and it "
                  "shares much vocabulary with Javanese, Sundanese and Indonesian. Shared "
                  "vocabulary is NOT by itself an error. Judge whether a Cirebonese "
                  "speaker would accept the text, not whether it matches one particular "
                  "regional standard."),
        "reference": {"zero_shot_phase42_acceptable": 0.560,
                      "spearman_ordering_vs_human": 0.037},
    },
    "balinese": {
        "csv": ROOT / "dataset/annotation/Balinese Quality Check - Annotation Sheets - ban.csv",
        "name": "Balinese",
        "extra": "",
        "reference": {"zero_shot_phase39_kappa": 0.4588,
                      "zero_shot_phase39_bad_recall": 0.637,
                      "human_ceiling_kappa": 0.4742},
    },
}


def build_system(lang, shots):
    """phase39's rubric, parameterised by language, optionally with worked examples."""
    cfg = LANGS[lang]
    name = cfg["name"]
    s = f"""You are a strict evaluator of {name} text quality. You will be shown an
Indonesian source sentence and a {name} text that was machine-generated from it.

Rate the {name} text on exactly this three-level scale, which mirrors what native
annotators were asked:

  GOOD - natural, idiomatic {name}. A native speaker would change nothing.
  OK   - understandable and usable {name}, but a native speaker would replace some
         individual words. This includes text that is grammatically fine but uses the
         wrong SPEECH LEVEL (familiar/ngoko forms where the polite/krama form belongs,
         e.g. using a low-register pronoun or verb), and text with a few Indonesian
         words left untranslated.
  BAD  - not usable. Mostly Indonesian left untranslated, invented word forms that are
         not {name}, or so garbled that fixing individual words would not save it.

Judge the LANGUAGE, not the factual content, and not the length. The two most common
real defects are (1) wrong speech level and (2) untranslated Indonesian carry-over --
weigh those, but note that a couple of wrong words is OK, not BAD."""
    if cfg["extra"]:
        s += "\n\n" + cfg["extra"]
    if shots:
        s += ("\n\nWORKED EXAMPLES. These are real items already rated by the native "
              "annotators whose judgement you are reproducing. Calibrate your bar to "
              "match them -- in particular, note how much imperfection they still "
              "rate as acceptable.\n")
        for k, sh in enumerate(shots, 1):
            s += (f"\nEXAMPLE {k}\nIndonesian source:\n{sh['src'][:400]}\n"
                  f"{name} text:\n{sh['hyp'][:600]}\n"
                  f"Annotator rating: {{\"level\": \"{sh['human']}\", "
                  f"\"acceptable\": {str(sh['human'] != 'BAD').lower()}}}\n")
    s += """

Reply with ONLY a JSON object, no other text:
{"level": "GOOD" | "OK" | "BAD", "acceptable": true | false, "reason": "<=15 words"}

"acceptable" means the text clears a minimum usability bar: true for GOOD and OK,
false for BAD."""
    return s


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


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - m) / d, 4), round((c + m) / d, 4))


def load_gold(lang):
    d = pd.read_csv(LANGS[lang]["csv"])
    d = d.dropna(subset=["QC Verdict", "Teks Sintetis Awal", "Teks Referensi"])
    rows = []
    for _, r in d.iterrows():
        hyp = str(r["Teks Sintetis Awal"])
        h = hashlib.sha1(hyp.encode()).hexdigest()
        a1, a2 = SHORT.get(r.get("ANT01 QC")), SHORT.get(r.get("ANT02 QC"))
        rows.append({"id": "it_" + h[:16], "src": str(r["Teks Referensi"]), "hyp": hyp,
                     "human": SHORT.get(r["QC Verdict"]), "ant01": a1, "ant02": a2,
                     "seed": int(h[:8], 16) % (2 ** 31)})
    return [r for r in rows if r["human"]]


def pick_shots(rows, n_per_level, seed):
    """Stratified shots by consensus level; fall back to single-annotator BAD when the
    consensus has none, which is exactly the Cirebonese situation."""
    rng = random.Random(seed)
    shots, notes = [], {}
    for lv in ("GOOD", "OK", "BAD"):
        pool = [r for r in rows if r["human"] == lv]
        src = "consensus"
        if not pool and lv == "BAD":
            pool = [r for r in rows if r["ant01"] == "BAD" or r["ant02"] == "BAD"]
            src = "single_annotator_fallback"
        take = min(n_per_level, len(pool))
        picked = rng.sample(pool, take) if take else []
        for p in picked:
            shots.append({**p, "human": lv})
        notes[lv] = {"requested": n_per_level, "taken": take, "source": src,
                     "pool_size": len(pool)}
    rng.shuffle(shots)
    return shots, notes


def judge_one(client, lang, arm, system, row, budget, max_tokens, tries=5):
    if budget.exceeded():
        return None
    user = (f"Indonesian source:\n{row['src'][:2500]}\n\n"
            f"{LANGS[lang]['name']} text to rate:\n{row['hyp'][:2500]}\n\nRate it.")
    # RETRY ON 429. The first run of this script lost 162 requests to
    # model_limit_rpm on gemini-3.7-flash, and -- worse than the loss itself -- the
    # losses were ARM-ASYMMETRIC (66 dropped from the Cirebonese few-shot arm against
    # 8 from its zero-shot arm), because the few-shot prompt is 3x longer and hits the
    # limiter harder. That turned a within-item comparison into a between-sample one
    # and made few-shot look better on Balinese than the paired data says it is.
    # Retrying is therefore a correctness fix, not just a throughput one.
    r = None
    for attempt in range(tries):
        try:
            r = chat(client, system, user, seed=row["seed"], model=JUDGE,
                     max_tokens=max_tokens, temperature=0.0)
            break
        except Exception as e:
            if "429" not in str(e) and "RateLimit" not in type(e).__name__:
                return {"id": row["id"], "lang": lang, "arm": arm,
                        "error": f"{type(e).__name__}: {e}"}
            if attempt == tries - 1:
                return {"id": row["id"], "lang": lang, "arm": arm,
                        "error": f"{type(e).__name__}: {e}"}
            time.sleep(min(30.0, 2.0 * (2 ** attempt)) * (0.5 + random.random()))
    budget.add(r)
    p = parse_reply(r.get("content") or "")
    return {"id": row["id"], "lang": lang, "arm": arm, "human": row["human"],
            "finish": r.get("finish_reason"),
            **(p or {"level": None, "acceptable": None, "reason": "UNPARSED"})}


def analyse(rows_out, gold_by_id):
    parsed = [v for v in rows_out if v.get("level")]
    if not parsed:
        return {"n": len(rows_out), "parsed": 0}
    jl = [v["level"] for v in parsed]
    hl = [v["human"] for v in parsed]
    jb = [v["acceptable"] for v in parsed]
    hb = [h != "BAD" for h in hl]
    gold_bad = sum(1 for x in hb if not x)
    tp = sum(1 for x, y in zip(jb, hb) if not x and not y)
    fp = sum(1 for x, y in zip(jb, hb) if not x and y)
    fn = sum(1 for x, y in zip(jb, hb) if x and not y)
    n_acc = sum(1 for x in jb if x)
    lo, hi = wilson(n_acc, len(parsed))
    conf = Counter((h, j) for h, j in zip(hl, jl))
    return {
        "n": len(rows_out), "parsed": len(parsed),
        "unparsed": len(rows_out) - len(parsed),
        "truncated": sum(1 for v in rows_out if v.get("finish") == "length"),
        "judge_acceptable_rate": round(n_acc / len(parsed), 4),
        "judge_acceptable_wilson95": [lo, hi],
        "human_acceptable_rate": round(sum(hb) / len(parsed), 4),
        "kappa_vs_consensus": kappa(jl, hl, LEVELS),
        "exact_agreement": round(sum(1 for x, y in zip(jl, hl) if x == y) / len(parsed), 4),
        "gold_bad": gold_bad,
        "bad_recall": round(tp / gold_bad, 4) if gold_bad else None,
        "false_alarms": fp, "bad_missed": fn,
        "bad_good_confusions": conf[("BAD", "GOOD")] + conf[("GOOD", "BAD")],
        "judge_distribution": dict(Counter(jl)),
        "confusion": {f"{h}->{j}": c for (h, j), c in sorted(conf.items())},
    }


def analyse_paired(rows, lang):
    """PRIMARY ANALYSIS: compare the two arms only on items BOTH of them scored.

    The unpaired per-arm summaries are kept for reference but must not be compared
    across arms. Dropped requests are not missing at random -- the few-shot prompt is
    ~3x longer, so it is rate-limited more often -- and on the first run that attrition
    alone flipped the sign of the Balinese kappa comparison (unpaired said 0.4657 ->
    0.4915, i.e. improvement; paired says 0.5212 -> 0.4929, i.e. degradation).
    Pairing removes the confound completely, so it is what the verdict reads.
    """
    idx = {arm: {v["id"]: v for v in rows
                 if v.get("lang") == lang and v.get("arm") == arm and v.get("level")}
           for arm in ("zero", "few")}
    common = sorted(set(idx["zero"]) & set(idx["few"]))
    if not common:
        return None
    hl = [idx["zero"][i]["human"] for i in common]
    gold_bad = sum(1 for h in hl if h == "BAD")
    out = {"n_paired": len(common), "gold_bad": gold_bad,
           "human_acceptable_rate": round(sum(1 for h in hl if h != "BAD") / len(common), 4),
           "arms": {}}
    for arm in ("zero", "few"):
        jl = [idx[arm][i]["level"] for i in common]
        jb = [idx[arm][i]["acceptable"] for i in common]
        tp = sum(1 for j, h in zip(jb, hl) if not j and h == "BAD")
        fp = sum(1 for j, h in zip(jb, hl) if not j and h != "BAD")
        out["arms"][arm] = {
            "judge_acceptable_rate": round(sum(jb) / len(common), 4),
            "kappa_vs_consensus": kappa(jl, hl, LEVELS),
            "bad_recall": round(tp / gold_bad, 4) if gold_bad else None,
            "false_alarms": fp,
            "judge_distribution": dict(Counter(jl)),
        }
    # McNemar on the acceptable/BAD flips: is the shift one-directional?
    z = [idx["zero"][i]["acceptable"] for i in common]
    f = [idx["few"][i]["acceptable"] for i in common]
    b = sum(1 for x, y in zip(z, f) if x and not y)
    c = sum(1 for x, y in zip(z, f) if not x and y)
    out["flips"] = {"acceptable_to_bad": b, "bad_to_acceptable": c,
                    "mcnemar_chi2": round((abs(b - c) - 1) ** 2 / (b + c), 4)
                    if (b + c) else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse-only", action="store_true",
                    help="recompute from the saved raw jsonl, spending nothing")
    ap.add_argument("--shots-per-level", type=int, default=3)
    ap.add_argument("--budget", type=float, default=0.60)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--price", default="0.10,0.40")
    ap.add_argument("--langs", default="cirebonese,balinese")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    pp, pc = [float(x) * 1e-6 for x in args.price.split(",")]
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]

    setup, plan = {}, []
    for lang in langs:
        gold = load_gold(lang)
        shots, notes = pick_shots(gold, args.shots_per_level, seed=5050)
        shot_ids = {s["id"] for s in shots}
        evalrows = [r for r in gold if r["id"] not in shot_ids]
        sys_zero = build_system(lang, [])
        sys_few = build_system(lang, shots)
        setup[lang] = {"gold_n": len(gold), "shots": len(shots),
                       "shot_notes": notes, "eval_n": len(evalrows),
                       "human_consensus": dict(Counter(r["human"] for r in gold)),
                       "reference": LANGS[lang]["reference"],
                       "system_zero_chars": len(sys_zero),
                       "system_few_chars": len(sys_few)}
        for arm, system in (("zero", sys_zero), ("few", sys_few)):
            for r in evalrows:
                plan.append((lang, arm, system, r))
        print(f"{lang}: gold {len(gold)}, shots {len(shots)} "
              f"({ {k: v['taken'] for k, v in notes.items()} }), eval {len(evalrows)}")
        for lv, v in notes.items():
            if v["source"] != "consensus":
                print(f"  NOTE {lv} shots came from {v['source']} "
                      f"(consensus has none) -- pool {v['pool_size']}")
        print(f"  human consensus: {setup[lang]['human_consensus']}")

    print(f"\nrequests {len(plan)}  judge {JUDGE}")
    est = sum((len(s) / 4 + 700) * pp + 100 * pc for _, _, s, _ in plan)
    print(f"rough cost estimate ${est:.3f}, hard cap ${args.budget:.2f}")
    if args.dry_run:
        for lang in langs:
            print(f"\n=== {lang} few-shot system prompt "
                  f"({setup[lang]['system_few_chars']} chars) ===")
            print(build_system(lang, pick_shots(load_gold(lang),
                                                args.shots_per_level, 5050)[0])[:3000])
        return

    if args.analyse_only:
        out = [json.loads(l) for l in RAW.open(encoding="utf-8")]
        spent = 0.0
        print(f"\n--analyse-only: reusing {len(out)} saved rows from {RAW.name}, "
              f"spending nothing")
    else:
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
        out = []
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(judge_one, client, lang, arm, system, r, budget,
                              args.max_tokens) for lang, arm, system, r in plan]
            for n, f in enumerate(cf.as_completed(futs), 1):
                v = f.result()
                if v:
                    out.append(v)
                if n % 100 == 0:
                    print(f"  {n}/{len(plan)}  spent ${budget.spent:.4f}", flush=True)
        with open(RAW, "w", encoding="utf-8") as fh:
            for v in out:
                fh.write(json.dumps(v, ensure_ascii=False) + "\n")
        spent = budget.spent

    errs = [v for v in out if v.get("error")]
    if errs:
        kinds = Counter(v["error"].split(":")[0] for v in errs)
        per_arm = Counter(f"{v['lang']}/{v['arm']}" for v in errs)
        print(f"\nDROPPED {len(errs)} requests to errors {dict(kinds)}")
        print(f"  by arm: {dict(per_arm)}")
        print("  -> unpaired per-arm numbers are NOT comparable across arms; "
              "the paired table below is the real result.")

    res = {"exp": "phase50_judge_fewshot", "judge": JUDGE,
           "shots_per_level": args.shots_per_level,
           "spend_usd": round(spent, 4), "setup": setup,
           "dropped_requests": len(errs),
           "dropped_by_arm": dict(Counter(f"{v['lang']}/{v['arm']}" for v in errs)),
           "unpaired_reference_only": {}, "paired": {}}
    for lang in langs:
        res["unpaired_reference_only"][lang] = {}
        for arm in ("zero", "few"):
            rs = [v for v in out if v.get("lang") == lang and v.get("arm") == arm
                  and not v.get("error")]
            res["unpaired_reference_only"][lang][arm] = analyse(rs, None)
        p = analyse_paired(out, lang)
        if p:
            res["paired"][lang] = p

    # The verdict, read off the PAIRED numbers and stated as a rule so it cannot be
    # talked into a pass.
    verdict = {}
    cbn, ban = res["paired"].get("cirebonese"), res["paired"].get("balinese")
    if cbn:
        z, f = cbn["arms"]["zero"], cbn["arms"]["few"]
        verdict["cirebonese_acceptable_zero"] = z["judge_acceptable_rate"]
        verdict["cirebonese_acceptable_few"] = f["judge_acceptable_rate"]
        verdict["cirebonese_human"] = cbn["human_acceptable_rate"]
        verdict["cirebonese_gap_closed"] = round(
            (f["judge_acceptable_rate"] - z["judge_acceptable_rate"])
            / max(1e-9, cbn["human_acceptable_rate"] - z["judge_acceptable_rate"]), 4)
    if ban:
        z, f = ban["arms"]["zero"], ban["arms"]["few"]
        verdict["balinese_kappa_zero"] = z["kappa_vs_consensus"]
        verdict["balinese_kappa_few"] = f["kappa_vs_consensus"]
        verdict["balinese_bad_recall_zero"] = z["bad_recall"]
        verdict["balinese_bad_recall_few"] = f["bad_recall"]
        verdict["balinese_false_alarms_zero"] = z["false_alarms"]
        verdict["balinese_false_alarms_few"] = f["false_alarms"]
        # Discrimination is kappa, NOT BAD recall. Recall alone rises for free on any
        # judge that grows more severe, so reading it on its own would score a
        # no-machine as an improvement -- the mirror of the yes-machine trap.
        held = (f["kappa_vs_consensus"] is not None and z["kappa_vs_consensus"] is not None
                and f["kappa_vs_consensus"] >= z["kappa_vs_consensus"] - 0.02)
        verdict["balinese_discrimination_held"] = bool(held)
        if cbn:
            verdict["PASS"] = bool(held and verdict["cirebonese_gap_closed"] >= 0.5)
    res["verdict"] = verdict
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\nspend ${spent:.4f}")
    print(f"\nPAIRED -- each arm scored on the SAME items (the real comparison)")
    print(f"{'lang':11s} {'arm':5s} {'n':>4s} {'judge acc':>10s} {'human acc':>10s} "
          f"{'kappa':>7s} {'BADrec':>7s} {'FA':>4s} {'distribution'}")
    for lang in langs:
        p = res["paired"].get(lang)
        if not p:
            continue
        for arm in ("zero", "few"):
            a = p["arms"][arm]
            print(f"{lang:11s} {arm:5s} {p['n_paired']:>4d} "
                  f"{a['judge_acceptable_rate']:>10.3f} "
                  f"{p['human_acceptable_rate']:>10.3f} "
                  f"{str(a['kappa_vs_consensus'])[:7]:>7s} "
                  f"{str(a['bad_recall']):>7s} {a['false_alarms']:>4d} "
                  f"{a['judge_distribution']}")
        fl = p["flips"]
        print(f"{'':11s} flips: acceptable->BAD {fl['acceptable_to_bad']}, "
              f"BAD->acceptable {fl['bad_to_acceptable']}, "
              f"McNemar chi2 {fl['mcnemar_chi2']}")
    print("\nVERDICT")
    for k, v in verdict.items():
        print(f"  {k}: {v}")
    if verdict.get("PASS") is True:
        print("\n  -> few-shot GIVES US a Cirebonese instrument: the acceptable bar moved "
              "toward the humans\n     AND Balinese discrimination survived. #25 can close.")
    elif verdict.get("PASS") is False:
        print("\n  -> FAILED. Read the flips before concluding anything about WHY: if the "
              "shift is one-\n     directional in both languages, the examples did not "
              "teach a bar at all, they just moved\n     severity, and no amount of "
              "re-picking shots will fix that.")
    print(f"\nwrote {OUT}")
    print("PHASE50 COMPLETE")


if __name__ == "__main__":
    main()
