#!/usr/bin/env python
"""Phase 48: does the one-clause prompt fix generalise to BALINESE?

WHY ASK. #74 (phase37) showed a single added sentence moved the Cirebonese generator
from ngoko to krama: register score 0.218 -> 0.805 on gpt-oss-120b, and it transferred
to SEA-LION. That is the cheapest quality lever found so far. Balinese is the harder
language -- annotators marked roughly 30% of it unusable against Cirebonese's ~2% --
so the lever is worth more there if it works at all.

BUT THE ERROR IS NOT THE SAME ERROR, AND THE METRIC MUST FOLLOW.
#72 mined both annotation sheets. The two languages fail differently:

    language     substitutions   Indonesian carry-over   source found in output
    Cirebonese        1497              11.4%                   94.1%
    Balinese           836              39.1%                   80.6%

Cirebonese's corrections are dominated by ngoko->krama alternations, which is why a
register clause was the right lever there. Balinese's are dominated by Indonesian
words left untranslated -- tahun->warsa, dalam->ring, dirilis->kamedalang,
sekarang->mangkin, disebut->kasengguh. Copying phase37's design across unchanged
would test the wrong hypothesis and, worse, would probably "pass" for the wrong
reason, because several Balinese alus targets are ALSO the words an Indonesian-
contaminated output would avoid.

SO THIS RUNS THREE ARMS, NOT TWO:
    base    the production prompt, unchanged
    alus    + one sentence asking for basa alus          (the phase37 lever)
    noidn   + one sentence forbidding Indonesian words   (the lever Balinese needs)

and scores TWO independent metrics on every arm:
    register_score  = alus_hits / (alus_hits + andap_hits)
    carryover_rate  = indonesian_hits / (indonesian_hits + balinese_hits)

Reporting both against all three arms is what makes the result readable: it separates
"the clause worked" from "the clause moved the other axis as a side effect", and a
clause that improves one metric by wrecking the other is visible instead of hidden.

THE REGISTER LIST IS THIN, AND THAT IS ITSELF A RESULT. Curating #72's Balinese
top-50 the same way phase37 curated Cirebonese's leaves only FIVE scorable andap->alus
pairs, against Cirebonese's twenty-one. There is no way to pad this honestly: the
Balinese annotators simply did not correct for speech level very much. A weak or noisy
register result here should therefore be read as "there was little register error to
fix", not as "the clause failed" -- and the carryover arm is where the signal should
be. The thinness is reported with the numbers so the two cannot be confused.

EXPECTATION (user, 2026-08-24): the bar is "acceptable", not native-perfect. Balinese
starts further from that bar than Cirebonese did, so a partial move counts.
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import statistics
import sys
import threading
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))

import e2_generate as e2  # noqa: E402
import llm_client  # noqa: E402
from llm_client import get_client, chat  # noqa: E402
from lexicon_utils import s_lexicon_score, lexicon_hints  # noqa: E402
from lid_utils import check_text  # noqa: E402

LANG = "balinese"
POOL_PATH = ROOT / "autoresearch/exp/cache/gap_exemplar_pool_ban_filtered.json"
TAXONOMY = ROOT / "autoresearch/experiments/results/phase36_correction_taxonomy.json"
PRICE_PROMPT, PRICE_COMPLETION = 0.03e-6, 0.17e-6
SEED = 4848

# Each arm adds exactly ONE sentence, so the manipulation stays isolated the way
# phase34's length clause and phase37's krama clause were.
CLAUSES = {
    "base": "",
    "alus": (" Gunakan ragam bahasa Bali yang halus (basa alus), bukan ragam "
             "kasar atau andap sehari-hari."),
    "noidn": (" Jangan menyisakan satu pun kata bahasa Indonesia; setiap kata "
              "harus kata bahasa Bali."),
}


def build_system_arm(lang, arm):
    base = e2.build_system(lang)
    clause = CLAUSES[arm]
    if not clause:
        return base
    marker = "ATURAN KETAT:"
    i = base.find(marker)
    return base[:i] + clause.strip() + " " + base[i:] if i > 0 else base + clause


# ---------------------------------------------------------------------------
# METRIC 1: SPEECH LEVEL (andap -> alus).  Curated from #72's Balinese top-50 by
# the same rule phase37 used: keep only pairs where BOTH sides are genuine Balinese
# and the correction is a register alternation rather than something else.
# ---------------------------------------------------------------------------
REGISTER_PAIRS = [
    ("taun", "warsa"),          # year, andap -> alus
    ("nyidaang", "prasida"),    # be able to, andap -> alus
    ("bisain", "prasida"),      # be able to, colloquial -> alus
    ("dumadi", "dados"),        # become, andap -> alus
    ("simalu", "kapertama"),    # first, andap -> alus
]

# ---------------------------------------------------------------------------
# METRIC 2: INDONESIAN CARRY-OVER.  Pairs where the annotator replaced an
# Indonesian word with a Balinese one. This is Balinese's DOMINANT error class
# (39.1% of all substitutions) and the one the noidn arm targets.
# ---------------------------------------------------------------------------
CARRYOVER_PAIRS = [
    ("tahun", ["warsa", "taun"]),
    ("dalam", ["ring", "sajeroning"]),
    ("dirilis", ["kamedalang", "kawedar"]),
    ("sekarang", ["mangkin"]),
    ("pertama", ["kapertama"]),
    ("disebut", ["kasengguh"]),
    ("sedang", ["sedeng"]),
    ("oleh", ["olih"]),
    ("dengan", ["sareng"]),
    ("didirikan", ["kakaryanin"]),
    ("hal", ["indik"]),
    ("badan", ["awak"]),
    ("nama", ["adan", "wasta"]),
    ("sebuah", ["silih tunggil", "satunggil"]),
]

# Everything dropped, with the reason, so nothing is quietly discarded. Same
# discipline as phase37: a pair that cannot be scored cleanly is reported, not used.
EXCLUDED_REASONS = {
    "ambiguous_indonesian_and_andap": [
        # "di" is simultaneously the Indonesian preposition and Balinese andap, so
        # di->ring (x5) would be counted by BOTH metrics and cannot separate them.
        "di->ring",
    ],
    "morphology_not_register": [
        # active -> passive ka- prefixing, and nominalisation. Real corrections,
        # but they are voice/derivation, not speech level.
        "nyengguh->kasengguh", "karya->pakaryan", "mabalapan->balapan",
    ],
    "indonesian_source_not_balinese": [
        # source word is itself Indonesian-derived, so it belongs to the carry-over
        # metric, never to the register one.
        "ngacu->nginutin", "ngacu->anut", "ngojong->kalaksanayang",
    ],
    "invented_word_form": [
        # "abulih" is not a Balinese word at all -- annotators deleted it (x9) or
        # replaced it (x12). This is a THIRD error class (hallucinated morphology)
        # that neither clause addresses and that no word-pair metric can score.
        "abulih->-", "abulih->satunggil", "abulih->silih sinunggil",
        "cegur->musik", "cegur->gending", "abah->karakter", "kesuma->luwih",
    ],
    "annotators_contradict": [
        # tahun->warsa (x11) wants the alus form while tahun->taun (x5) accepts the
        # andap one; antuk->olih runs alus->andap, the opposite direction to the
        # rest. Mirrors the ning<->teng contradiction phase37 found in Cirebonese,
        # and is scored in the carry-over metric (where both targets are Balinese
        # and therefore both count as a fix) but never in the register one.
        "antuk->olih", "punika->puniki",
    ],
    "calendar_terms_target_is_indonesian": [
        "ala ayu->tanggal", "ala ayu->pinanggal", "ariang->dina",
    ],
}


def load_human_counts():
    """Attach #72's raw frequency to each pair, so the thin list is auditable."""
    tax = json.loads(TAXONOMY.read_text())
    return {(e["src"], e["tgt"]): e["count"]
            for e in tax["languages"][LANG]["top_50"]}


def count_words(text, words):
    t = text.lower()
    return sum(len(re.findall(r"\b" + re.escape(w) + r"\b", t)) for w in words)


class Budget:
    def __init__(self, cap):
        self.cap, self.spent, self._l = cap, 0.0, threading.Lock()
        self.p = self.c = 0

    def add(self, r):
        u = r.get("usage") or {}
        with self._l:
            self.p += int(u.get("prompt_tokens") or 0)
            self.c += int(u.get("completion_tokens") or 0)
            self.spent = self.p * PRICE_PROMPT + self.c * PRICE_COMPLETION

    def exceeded(self):
        with self._l:
            return self.spent >= self.cap


def gen_one(client, model, arm, i, donor, budget, max_tokens):
    if budget.exceeded():
        return None
    hints = lexicon_hints(donor, LANG, max_hints=10)
    system = build_system_arm(LANG, arm)
    user = e2.build_user(LANG, donor, hints)
    try:
        r = chat(client, system, user, seed=e2.seed_for(LANG, "A", "reg48", i),
                 model=model, max_tokens=max_tokens, temperature=1.0, top_p=0.95)
    except Exception as e:
        return {"i": i, "arm": arm, "error": f"{type(e).__name__}: {e}"}
    budget.add(r)
    text = (r["content"] or "").strip()
    rec = {"i": i, "arm": arm, "text": text, "n_words": len(text.split())}
    if len(text) >= e2.MIN_CHARS:
        ok, reason, label, prob = check_text(text, LANG)
        rec.update({"lid_ok": bool(ok),
                    "s_lexicon": round(s_lexicon_score(text, LANG), 4)})
        rec["passed"] = bool(ok) and rec["s_lexicon"] >= 0.15
    else:
        rec.update({"lid_ok": False, "passed": False, "too_short": True})
    return rec


def score_arm(rows, andap, alus, idn_words, bal_words):
    """Both metrics, corpus-level and per-document, for one arm."""
    an = sum(count_words(r["text"], andap) for r in rows)
    al = sum(count_words(r["text"], alus) for r in rows)
    idn = sum(count_words(r["text"], idn_words) for r in rows)
    bal = sum(count_words(r["text"], bal_words) for r in rows)
    per_reg = [(count_words(r["text"], alus), count_words(r["text"], andap))
               for r in rows]
    per_car = [(count_words(r["text"], idn_words), count_words(r["text"], bal_words))
               for r in rows]
    reg_docs = [a / (a + b) for a, b in per_reg if (a + b) > 0]
    car_docs = [a / (a + b) for a, b in per_car if (a + b) > 0]
    return {
        "n": len(rows),
        "andap_hits": an, "alus_hits": al,
        "register_score": round(al / (al + an), 4) if (al + an) else None,
        "docs_with_register_marker": len(reg_docs),
        "mean_doc_register_score": (round(statistics.mean(reg_docs), 4)
                                    if reg_docs else None),
        "indonesian_hits": idn, "balinese_hits": bal,
        "carryover_rate": round(idn / (idn + bal), 4) if (idn + bal) else None,
        "docs_with_carryover_marker": len(car_docs),
        "mean_doc_carryover_rate": (round(statistics.mean(car_docs), 4)
                                    if car_docs else None),
        "docs_with_any_indonesian": sum(1 for a, _ in per_car if a > 0),
        "pass_rate": round(sum(1 for r in rows if r.get("passed")) / len(rows), 4),
        "median_words": statistics.median([r["n_words"] for r in rows]),
        "mean_s_lexicon": round(statistics.mean(
            [r["s_lexicon"] for r in rows if "s_lexicon" in r]), 4)
        if any("s_lexicon" in r for r in rows) else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["openrouter", "local"], default="openrouter")
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--n", type=int, default=100, help="donors; requests = 3n")
    ap.add_argument("--budget", type=float, default=0.30)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.backend == "openrouter":
        model = args.model or "openai/gpt-oss-120b"
        base_url = args.base_url or "https://openrouter.ai/api/v1"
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
    else:
        model = args.model or "sealion"
        base_url = args.base_url or "http://127.0.0.1:8080/v1"
        llm_client.LOCAL_API_KEY = "not-needed"

    label = args.label or re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
    out = ROOT / f"autoresearch/experiments/results/phase48_register_ban__{label}.json"
    raw = ROOT / f"autoresearch/experiments/results/phase48_register_ban__{label}.jsonl"

    counts = load_human_counts()
    andap = [a for a, b in REGISTER_PAIRS]
    alus = [b for a, b in REGISTER_PAIRS]
    idn_words = [a for a, bs in CARRYOVER_PAIRS]
    bal_words = [w for a, bs in CARRYOVER_PAIRS for w in bs]

    print(f"backend {args.backend}  model {model}  base_url {base_url}")
    print(f"register pairs (andap->alus): {len(REGISTER_PAIRS)}  "
          f"<- THIN by construction, see docstring")
    print("  " + ", ".join(f"{a}->{b}" for a, b in REGISTER_PAIRS))
    print(f"carry-over pairs (indonesian->balinese): {len(CARRYOVER_PAIRS)}")
    print("  " + ", ".join(f"{a}->{bs[0]}" for a, bs in CARRYOVER_PAIRS[:8]) + " ...")
    print(f"excluded: {sum(len(v) for v in EXCLUDED_REASONS.values())} pairs in "
          f"{len(EXCLUDED_REASONS)} categories")

    pool = json.loads(POOL_PATH.read_text())
    rng = random.Random(SEED)
    donors = [pool[j]["text"] for j in rng.sample(range(len(pool)), args.n)]
    del pool
    plan = [(arm, k, d) for k, d in enumerate(donors) for arm in CLAUSES]
    print(f"donors {len(donors)}, arms {list(CLAUSES)}, requests {len(plan)}")
    if args.backend == "openrouter":
        est = len(plan) * (700 * PRICE_PROMPT + args.max_tokens * PRICE_COMPLETION)
        print(f"rough cost estimate ${est:.3f}, hard cap ${args.budget:.2f}")
    if args.dry_run:
        for arm in CLAUSES:
            print(f"\n--- {arm} system prompt ---\n"
                  + build_system_arm(LANG, arm)[:520])
        return

    budget = Budget(args.budget)
    client = get_client(base_url)
    outrows = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(gen_one, client, model, arm, k, d, budget, args.max_tokens)
                for arm, k, d in plan]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            if r:
                outrows.append(r)
            if n % 40 == 0:
                print(f"  {n}/{len(plan)}  spent ${budget.spent:.4f}", flush=True)
    with open(raw, "w", encoding="utf-8") as fh:
        for r in outrows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok = [r for r in outrows if not r.get("error")]
    res = {"exp": "phase48_register_probe_ban", "backend": args.backend,
           "model": model, "n_requests": len(plan), "n_ok": len(ok),
           "n_error": len(outrows) - len(ok), "spend_usd": round(budget.spent, 4),
           "clauses": CLAUSES,
           "register_pairs": [{"andap": a, "alus": b, "human_count": counts.get((a, b), 0)}
                              for a, b in REGISTER_PAIRS],
           "carryover_pairs": [{"indonesian": a, "balinese": bs,
                                "human_count": sum(counts.get((a, b), 0) for b in bs)}
                               for a, bs in CARRYOVER_PAIRS],
           "excluded_pairs": EXCLUDED_REASONS,
           "cirebonese_reference": {
               "source": "phase37 / #74, gpt-oss-120b",
               "register_score_base": 0.218, "register_score_krama": 0.805,
               "note": "21 scorable register pairs there vs 5 here"},
           "arms": {}}
    for arm in CLAUSES:
        rows = [r for r in ok if r["arm"] == arm]
        if rows:
            res["arms"][arm] = score_arm(rows, andap, alus, idn_words, bal_words)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\nspend ${budget.spent:.4f}  ok {len(ok)}  errors {res['n_error']}")
    print(f"\n{'arm':7s} {'n':>4s} | {'andap':>6s} {'alus':>6s} {'REGISTER':>9s} "
          f"| {'idn':>5s} {'bal':>5s} {'CARRYOVER':>10s} {'docs w/idn':>11s} "
          f"| {'pass':>5s} {'words':>6s}")
    for arm in CLAUSES:
        a = res["arms"].get(arm)
        if not a:
            continue
        print(f"{arm:7s} {a['n']:>4d} | {a['andap_hits']:>6d} {a['alus_hits']:>6d} "
              f"{str(a['register_score']):>9s} | {a['indonesian_hits']:>5d} "
              f"{a['balinese_hits']:>5d} {str(a['carryover_rate']):>10s} "
              f"{a['docs_with_any_indonesian']:>11d} | {a['pass_rate']:>5.3f} "
              f"{a['median_words']:>6.0f}")
    base = res["arms"].get("base", {})
    for arm in ("alus", "noidn"):
        a = res["arms"].get(arm)
        if not a or not base:
            continue
        dr = ((a["register_score"] - base["register_score"])
              if a["register_score"] is not None and base["register_score"] is not None
              else None)
        dc = ((a["carryover_rate"] - base["carryover_rate"])
              if a["carryover_rate"] is not None and base["carryover_rate"] is not None
              else None)
        print(f"\n{arm} vs base:  register {dr:+.4f}   carry-over {dc:+.4f}"
              if dr is not None and dc is not None else f"\n{arm} vs base: incomparable")
    print(f"\nREAD IT WITH THE CAVEAT: the register list has only "
          f"{len(REGISTER_PAIRS)} pairs because Balinese annotators barely corrected "
          f"speech level.\nA flat register row means there was little to fix, not "
          f"that the clause failed. Carry-over is the axis that matters here.")
    print(f"\nwrote {out}")
    print("PHASE48 COMPLETE")


if __name__ == "__main__":
    main()
