#!/usr/bin/env python
"""Phase 37 (#74): can the generator's SPEECH LEVEL be fixed by the prompt?

WHY. #72 mined 2,333 human corrections out of the annotation sheets and found the
dominant error is not mistranslation but REGISTER: the generator emits valid
Cirebonese in the familiar (ngoko) level where annotators want the polite (krama)
level -- wong->tiang, bisa->saged, reang->kula, uwis->sampun, deweke->kiyambeke,
jero->dalem. Only 11.4% of Cirebonese corrections were untranslated Indonesian.

e2_generate.build_system never mentions speech level. It asks for "gaya alami dan
bervariasi" and leaves register entirely to the model. So the largest single error
class may be a missing sentence in a prompt -- the same shape of finding as #68/8j,
where one clause was holding document length flat.

THE METRIC IS FREE AND HUMAN-DERIVED. No judge is needed for the first pass. #72
gives matched (ngoko, krama) pairs that real annotators actually applied, so we can
just count which side of each pair the model produces:

    register_score = krama_hits / (krama_hits + ngoko_hits)

A prompt that works moves this up. Because both sides of every pair are attested
target-language words, this measures register specifically and not "how much
target language" -- which is exactly the axis s_lexicon is blind to (#25).

DESIGN. Paired within-run, copied from phase34_form_unclamp: same donors, same
seeds, same sampling, one clause changed. phase34's control reproduced the
production corpus to three decimals, so the design is known good.

BACKENDS. The hosted gpt-oss-120b is the reference, but it is not the model that
would generate at billion-token scale -- cost rules it out. So the same probe runs
against the models that plausibly WOULD: the local SEA-LION GGUF via llama.cpp, and
Qwen3-4B-Instruct-2507. Register control is only useful if it survives on a model
we can actually afford to run, so a hosted-only result would not settle anything.

    --backend openrouter   openai/gpt-oss-120b via OpenRouter   (no local GPU)
    --backend local        whatever is served at --base-url     (needs the GPU)

D013: the local backends need the GPU and must not run beside training.

EXPECTATION (user, 2026-08-24): the bar is "acceptable", not native-perfect. A
partial shift toward krama that clears the acceptable bar is a success; chasing a
perfect register match is not the goal under these data constraints.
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
POOL_PATH = ROOT / "autoresearch/exp/cache/gap_exemplar_pool_cbn_filtered.json"
TAXONOMY = ROOT / "autoresearch/experiments/results/phase36_correction_taxonomy.json"
PRICE_PROMPT, PRICE_COMPLETION = 0.03e-6, 0.17e-6
SEED = 8484

# The register clause. Deliberately ONE added sentence, so the manipulation is
# isolated exactly as phase34's length clause was.
KRAMA_CLAUSE = (
    " Gunakan ragam bahasa yang halus dan sopan (ragam krama/bebasan), "
    "bukan ragam ngoko sehari-hari."
)


def build_system_register(lang, add_clause):
    base = e2.build_system(lang)
    if not add_clause:
        return base
    # Insert before the ATURAN KETAT block so the strict-output rules stay last.
    marker = "ATURAN KETAT:"
    i = base.find(marker)
    return base[:i] + KRAMA_CLAUSE.strip() + " " + base[i:] if i > 0 else base + KRAMA_CLAUSE


# CURATED FROM #72's TOP-50. Taking the raw frequency list would fake the metric,
# because three kinds of pair in it are not register alternations at all:
#
#   1. Indonesian targets. "sekeret -> sebuah" (x30, the single most frequent pair)
#      corrects toward *sebuah*, a very common Indonesian determiner. Counting it on
#      the krama side means any Indonesian carry-over inflates the register score --
#      the metric would rise fastest on the WORST output. Same for sukat->sekitar,
#      wanua->daerah/wilayah, perucut->tanggal, kalebet->kalender, dawoh->tiba.
#   2. Spelling normalisations. jidwal->jadwal, welanda->belanda, wuku->buku.
#      Real corrections, but orthography, not speech level.
#   3. A contradiction. Annotators wrote BOTH ning->teng (x25) and teng->ning (x5),
#      so the two sides disagree on direction. That is itself a finding -- it matches
#      the regional variation in Cirebonese -- but it cannot be scored, so it is out.
#
# What remains are pairs that are standard Javanese/Cirebonese ngoko -> krama
# alternations. Everything excluded is still reported, so nothing is hidden.
REGISTER_PAIRS = [
    ("wong", "tiang"), ("bisa", "saged"), ("reang", "kula"), ("ngku", "kula"),
    ("uwis", "sampun"), ("deweke", "kiyambeke"), ("jero", "dalem"),
    ("loro", "kalih"), ("ana", "wonten"), ("iki", "niki"), ("enya", "niki"),
    ("telu", "tiga"), ("karo", "sareng"), ("kalawan", "sareng"),
    ("banyu", "toya"), ("akèh", "katah"), ("sira", "jenengan"),
    ("olih", "angsal"), ("amiji", "dados"), ("kanggo", "kangge"),
    ("yateka", "niku"),
]
EXCLUDED_REASONS = {
    "indonesian_target": ["sěkěrět->sebuah", "sukat->sekitar", "wanua->daerah",
                          "wanua->wilayah", "perucut->tanggal", "kalebet->kalender",
                          "dawoh->tiba", "tumbuhan->taneman", "untuk->ngangge"],
    "spelling_normalisation": ["jidwal->jadwal", "wélanda->belanda", "wuku->buku",
                               "kêdul->kidul", "diawor->diawori", "haran->namie"],
    "annotators_contradict": ["ning->teng", "teng->ning", "dening->teng",
                              "ke->teng", "di->teng", "ing->teng"],
}


def load_register_pairs(top_n=None):
    """Curated (ngoko, krama) pairs, with the human frequency attached for weight."""
    tax = json.loads(TAXONOMY.read_text())
    counts = {(e["src"], e["tgt"]): e["count"]
              for e in tax["languages"][LANG]["top_50"]}
    pairs = [(a, b, counts.get((a, b), 0)) for a, b in REGISTER_PAIRS]
    return pairs[:top_n] if top_n else pairs


def count_side(text, words):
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
    system = build_system_register(LANG, add_clause=(arm == "krama"))
    user = e2.build_user(LANG, donor, hints)
    try:
        r = chat(client, system, user, seed=e2.seed_for(LANG, "A", "reg37", i),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["openrouter", "local"], default="openrouter")
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--label", default=None, help="tag for the results filename")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--budget", type=float, default=0.50)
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
    out = ROOT / f"autoresearch/experiments/results/phase37_register__{label}.json"
    raw = ROOT / f"autoresearch/experiments/results/phase37_register__{label}.jsonl"

    pairs = load_register_pairs()
    ngoko = [a for a, b, c in pairs]
    krama = [b for a, b, c in pairs]
    print(f"backend {args.backend}  model {model}  base_url {base_url}")
    print(f"register pairs from #72: {len(pairs)}")
    print("  " + ", ".join(f"{a}->{b}" for a, b, _ in pairs[:10]))

    pool = json.loads(POOL_PATH.read_text())
    rng = random.Random(SEED)
    donors = [pool[j]["text"] for j in rng.sample(range(len(pool)), args.n)]
    del pool
    plan = [(arm, k, d) for k, d in enumerate(donors) for arm in ("base", "krama")]
    print(f"donors {len(donors)}, requests {len(plan)}")
    if args.backend == "openrouter":
        est = len(plan) * (700 * PRICE_PROMPT + args.max_tokens * PRICE_COMPLETION)
        print(f"rough cost estimate ${est:.3f}, cap ${args.budget:.2f}")
    if args.dry_run:
        print("\n--- base system prompt ---\n" + build_system_register(LANG, False)[:400])
        print("\n--- krama system prompt ---\n" + build_system_register(LANG, True)[:460])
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
    res = {"exp": "phase37_register_probe", "backend": args.backend, "model": model,
           "n_requests": len(plan), "n_ok": len(ok),
           "n_error": len(outrows) - len(ok),
           "spend_usd": round(budget.spent, 4),
           "register_pairs": [{"ngoko": a, "krama": b, "human_count": c}
                              for a, b, c in pairs],
           "excluded_pairs": EXCLUDED_REASONS}
    for arm in ("base", "krama"):
        rows = [r for r in ok if r["arm"] == arm]
        if not rows:
            continue
        ng = sum(count_side(r["text"], ngoko) for r in rows)
        kr = sum(count_side(r["text"], krama) for r in rows)
        per = [(count_side(r["text"], krama),
                count_side(r["text"], ngoko)) for r in rows]
        docs_any = sum(1 for k, g in per if (k + g) > 0)
        doc_scores = [k / (k + g) for k, g in per if (k + g) > 0]
        res[arm] = {
            "n": len(rows),
            "ngoko_hits": ng, "krama_hits": kr,
            "register_score": round(kr / (kr + ng), 4) if (kr + ng) else None,
            "docs_with_any_marker": docs_any,
            "mean_doc_register_score": round(statistics.mean(doc_scores), 4) if doc_scores else None,
            "pass_rate": round(sum(1 for r in rows if r.get("passed")) / len(rows), 4),
            "median_words": statistics.median([r["n_words"] for r in rows]),
        }
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\nspend ${budget.spent:.4f}  ok {len(ok)}  errors {res['n_error']}")
    print(f"{'arm':8s} {'n':>4s} {'ngoko':>7s} {'krama':>7s} {'reg score':>10s} "
          f"{'docs w/ marker':>15s} {'pass':>6s}")
    for arm in ("base", "krama"):
        a = res.get(arm)
        if not a:
            continue
        print(f"{arm:8s} {a['n']:>4d} {a['ngoko_hits']:>7d} {a['krama_hits']:>7d} "
              f"{str(a['register_score']):>10s} {a['docs_with_any_marker']:>15d} "
              f"{a['pass_rate']:>6.3f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
