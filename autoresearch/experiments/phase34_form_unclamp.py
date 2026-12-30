#!/usr/bin/env python
"""Phase 34 (#68, small batch): is Arm A's form clamped by the PROMPT or by the POOL?

WHAT 8i ESTABLISHED. Arm A's output length is statistically independent of the
donor it was given (r = 0.003) while Arm C's tracks its source (r = 0.589), and
Arm A's 876,924 documents span CV 0.22 with a hard maximum of 173 words. Two
candidate causes were identified and NOT separated:

  CLAMP 1 (prompt)  e2_generate.build_system hard-codes "menulis SATU paragraf
                    pendek (4-8 kalimat)" into every request.
  CLAMP 2 (pool)    gap_exemplar_pool_cbn_filtered.json is SAE activation
                    CHUNKS -- median 36 words, hard max 99 -- so there is no
                    long-form Indonesian donor to inherit structure from.

This batch tests CLAMP 1 alone, because it is the one that costs nothing to
change. Fixing clamp 2 means rebuilding the pool around source documents, which
is a much larger job and should only be paid for if clamp 1 turns out not to be
sufficient on its own.

DESIGN -- PAIRED, WITHIN-RUN. The obvious comparison (new outputs vs the existing
876,924-document corpus) is confounded: that corpus was generated on its own
model/provider/settings, months ago. So both arms run HERE, on the SAME donors,
in the SAME run:

    clamped   the exact current build_system, verbatim
    free      identical except the form instruction is sampled per request
              from five length bands

Same donor, same seed, same provider pin, same sampling. The only difference is
one clause of the system prompt, which is exactly the variable under test.

WHAT WOULD FALSIFY THE HYPOTHESIS. If the free arm's length distribution stays
narrow and donor-independent -- CV near the clamped arm's, r still near zero --
then the prompt is NOT the binding constraint and clamp 2 (the pool) is, which
would mean #68's cheap half does not work and the expensive half is required.

QUALITY IS A REAL COST HERE, NOT AN AFTERTHOUGHT. Longer generations have more
room to drift out of Cirebonese, and Arm A already loses ~38% of output to
language-ID rejection. Both arms are scored with the SAME lid_utils.check_text
and s_lexicon_score the production corpus used, and pass rates are reported per
band. A form win bought with a collapse in LID pass rate is not a win.

NOT TESTED HERE. Register, formality, and domain. Length is the axis that can be
measured without a judge; the others need one, and conflating them into this
batch would confound the length measurement. They remain open in #68.
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import random
import statistics
import sys
import threading
from collections import Counter
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))

import e2_generate as e2  # noqa: E402
import llm_client  # noqa: E402
from llm_client import get_client, chat  # noqa: E402
from lexicon_utils import s_lexicon_score, lexicon_hints  # noqa: E402
from lid_utils import check_text  # noqa: E402

LANG = "cirebonese"
MODEL = "openai/gpt-oss-120b"
BASE_URL = "https://openrouter.ai/api/v1"
PRICE_PROMPT, PRICE_COMPLETION = 0.03e-6, 0.17e-6

POOL_PATH = ROOT / "autoresearch/exp/cache/gap_exemplar_pool_cbn_filtered.json"
OUT = ROOT / "autoresearch/experiments/results/phase34_form_unclamp.json"
RAW = ROOT / "autoresearch/experiments/results/phase34_form_unclamp_raw.jsonl"

N_DONORS = 150          # x2 arms = 300 requests
MAX_SPEND_USD = 0.50
SEED = 4242
MAX_WORKERS = 8

# Five bands spanning ~1 to ~60 sentences. Band 2 is deliberately the CURRENT
# clamp restated, so the free arm contains a cell that should reproduce the
# clamped arm -- an internal control on the manipulation itself.
BANDS = [
    ("b1_single",  "SATU kalimat tunggal yang padat"),
    ("b2_current", "SATU paragraf pendek (4-8 kalimat)"),
    ("b3_double",  "DUA paragraf yang mengalir (10-16 kalimat)"),
    ("b4_article", "sebuah artikel pendek dengan 3-4 paragraf (20-30 kalimat)"),
    ("b5_long",    "sebuah artikel lengkap dengan beberapa paragraf (40-60 kalimat)"),
]


def build_system_free(lang, form_clause):
    """build_system with ONE clause swapped. Everything else is verbatim, so the
    manipulation is the form instruction and nothing else."""
    name = e2.LANG_NAME[lang]
    return (
        f"Kamu adalah penulis bahasa {name} yang mahir dan asli. Tugasmu: menulis "
        f"{form_clause} HANYA dalam bahasa {name} tentang topik yang sama "
        "dengan teks Indonesia yang diberikan sebagai konteks. Jangan menerjemahkan "
        "kalimat demi kalimat; tulis konten baru dengan gaya alami dan bervariasi. "
        "Gunakan beberapa kosakata yang disediakan jika cocok, tapi jangan memaksakan "
        "semuanya. ATURAN KETAT: keluarkan HANYA teks dalam bahasa tersebut, tanpa "
        "penjelasan, tanpa judul, tanpa markdown, tanpa terjemahan ke bahasa Indonesia, "
        "tanpa daftar pilihan, tanpa proses berpikir/penalaran sebelum jawabannya."
    )


class Budget:
    def __init__(self, cap):
        self.cap, self.spent, self._l = cap, 0.0, threading.Lock()
        self.prompt_tok = self.completion_tok = 0

    def add(self, r):
        u = r.get("usage") or {}
        with self._l:
            self.prompt_tok += int(u.get("prompt_tokens") or 0)
            self.completion_tok += int(u.get("completion_tokens") or 0)
            self.spent = (self.prompt_tok * PRICE_PROMPT
                          + self.completion_tok * PRICE_COMPLETION)

    def exceeded(self):
        with self._l:
            return self.spent >= self.cap


def words(t):
    return len((t or "").split())


def spread(xs):
    xs = [x for x in xs if x > 0]
    if len(xs) < 2:
        return {}
    m = statistics.mean(xs)
    sd = statistics.pstdev(xs)
    q = statistics.quantiles(xs, n=100) if len(xs) >= 100 else None
    return {
        "n": len(xs), "mean": round(m, 1), "median": round(statistics.median(xs), 1),
        "sd": round(sd, 1), "cv": round(sd / m, 4) if m else None,
        "min": min(xs), "max": max(xs),
        "p05": round(q[4], 1) if q else None, "p95": round(q[94], 1) if q else None,
    }


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    return round(num / (dx * dy), 4) if dx and dy else None


def gen_one(client, arm, i, donor, band_key, form_clause, budget):
    if budget.exceeded():
        return None
    hints = lexicon_hints(donor, LANG, max_hints=10)
    system = (e2.build_system(LANG) if arm == "clamped"
              else build_system_free(LANG, form_clause))
    user = e2.build_user(LANG, donor, hints)
    try:
        # max_tokens 2000: band 5 targets 40-60 sentences, and phase09 was bitten
        # by reasoning tokens sharing the completion budget and truncating output
        # mid-token. Effort stays low for the same reason.
        r = chat(client, system, user, seed=e2.seed_for(LANG, "A", "form34", i),
                 model=MODEL, max_tokens=2000, temperature=1.0, top_p=0.95)
    except Exception as e:
        return {"i": i, "arm": arm, "band": band_key,
                "error": f"{type(e).__name__}: {e}"}
    budget.add(r)
    text = (r["content"] or "").strip()
    rec = {"i": i, "arm": arm, "band": band_key, "text": text,
           "n_words": words(text), "donor_words": words(donor),
           "finish": r.get("finish_reason")}
    if len(text) >= e2.MIN_CHARS:
        ok, reason, label, prob = check_text(text, LANG)
        rec.update({"lid_ok": bool(ok), "lid_label": label,
                    "s_lexicon": round(s_lexicon_score(text, LANG), 4)})
        rec["passed"] = bool(ok) and rec["s_lexicon"] >= 0.15
    else:
        rec.update({"lid_ok": False, "passed": False, "too_short": True})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_DONORS)
    ap.add_argument("--budget", type=float, default=MAX_SPEND_USD)
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the request plan and cost estimate, call nothing.")
    args = ap.parse_args()

    # --- API key, same resolution order as phase12 --------------------------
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
    os.environ.setdefault("AUTORESEARCH_LLM_REASONING", "low")

    # --- donors -------------------------------------------------------------
    pool = json.loads(POOL_PATH.read_text())
    rng = random.Random(SEED)
    picks = rng.sample(range(len(pool)), args.n)
    donors = [(j, pool[j]["text"], pool[j].get("latent")) for j in picks]
    del pool

    # Each donor gets one band, cycled so bands are balanced and the SAME donor
    # appears in both arms -- paired, so donor difficulty cancels.
    plan = []
    for k, (j, text, latent) in enumerate(donors):
        band_key, clause = BANDS[k % len(BANDS)]
        for arm in ("clamped", "free"):
            plan.append((arm, j, text, band_key, clause, latent))

    print(f"donors {len(donors)}, requests {len(plan)} "
          f"({len(BANDS)} bands x {args.n // len(BANDS)} donors x 2 arms)")
    est = len(plan) * (700 * PRICE_PROMPT + 700 * PRICE_COMPLETION)
    print(f"rough cost estimate ${est:.3f}, hard cap ${args.budget:.2f}")
    if args.dry_run:
        for band_key, clause in BANDS:
            print(f"  {band_key:12s} -> menulis {clause}")
        return

    budget = Budget(args.budget)
    client = get_client(BASE_URL)
    out = []
    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(gen_one, client, arm, j, text, bk, cl, budget): (arm, j)
                for arm, j, text, bk, cl, _lat in plan}
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            if r:
                out.append(r)
            if n % 25 == 0:
                print(f"  {n}/{len(plan)}  spent ${budget.spent:.4f}", flush=True)
    with open(RAW, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    errs = [r for r in out if r.get("error")]
    ok = [r for r in out if not r.get("error")]
    res = {"exp": "phase34_form_unclamp", "model": MODEL, "n_requests": len(plan),
           "n_ok": len(ok), "n_error": len(errs),
           "spend_usd": round(budget.spent, 4),
           "prompt_tokens": budget.prompt_tok,
           "completion_tokens": budget.completion_tok,
           "baseline_from_phase32": {
               "armA_output_cv": 0.2243, "armA_median_words": 63.0,
               "armA_max_words": 173, "r_donor_to_output": 0.0032}}

    for arm in ("clamped", "free"):
        rows = [r for r in ok if r["arm"] == arm]
        lens = [r["n_words"] for r in rows]
        res[arm] = {
            "length": spread(lens),
            "r_donor_to_output": pearson([r["donor_words"] for r in rows], lens),
            "pass_rate": round(sum(1 for r in rows if r.get("passed")) / len(rows), 4) if rows else None,
            "lid_ok_rate": round(sum(1 for r in rows if r.get("lid_ok")) / len(rows), 4) if rows else None,
            "truncated": sum(1 for r in rows if r.get("finish") == "length"),
        }
        res[arm]["by_band"] = {}
        for bk, _ in BANDS:
            br = [r for r in rows if r["band"] == bk]
            if br:
                res[arm]["by_band"][bk] = {
                    "n": len(br),
                    "median_words": round(statistics.median([r["n_words"] for r in br]), 1),
                    "pass_rate": round(sum(1 for r in br if r.get("passed")) / len(br), 3),
                }

    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\nspend ${budget.spent:.4f}   ok {len(ok)}   errors {len(errs)}")
    print(f"{'arm':10s} {'n':>4s} {'med':>6s} {'cv':>7s} {'max':>6s} "
          f"{'r(donor)':>9s} {'pass':>6s} {'trunc':>6s}")
    for arm in ("clamped", "free"):
        a = res[arm]
        L = a["length"]
        if not L:
            continue
        print(f"{arm:10s} {L['n']:>4d} {L['median']:>6.0f} {L['cv']:>7.3f} "
              f"{L['max']:>6d} {a['r_donor_to_output'] if a['r_donor_to_output'] is not None else float('nan'):>9.4f} "
              f"{a['pass_rate']:>6.3f} {a['truncated']:>6d}")
    print("\nfree arm, per band (median words / pass rate):")
    for bk, clause in BANDS:
        b = res["free"]["by_band"].get(bk)
        c = res["clamped"]["by_band"].get(bk)
        if b:
            print(f"  {bk:12s} free {b['median_words']:>6.0f}w pass {b['pass_rate']:.2f}"
                  f"   | clamped {c['median_words']:>6.0f}w pass {c['pass_rate']:.2f}"
                  if c else f"  {bk:12s} free {b['median_words']:>6.0f}w")
    print(f"\nwrote {OUT}\nraw  {RAW}")


if __name__ == "__main__":
    main()
