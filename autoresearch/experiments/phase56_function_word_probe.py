#!/usr/bin/env python
"""Phase 56: can a MANDATORY closed-class block pull generation back into Cirebonese?

THE DISEASE, MEASURED. phase53 found the Arm C corpus sits at jav_lean 0.9964 against
real Cirebonese at 0.0005 -- on a balanced 23-vs-23 discriminative vocabulary, the
corpus we train on is indistinguishable from Javanese. phase55 then found the cause is
upstream of the generator and has three parts:

  1. s_lexicon is INVERTED on Cirebonese: real Javanese scores 0.4527, real Cirebonese
     0.4015. The production gate literally prefers Javanese, so raising its threshold
     makes the corpus more contaminated, not less.
  2. dict/cbn_idn.json contains the Javanese closed-class core as "Cirebonese" --
     ing, saka, kanthi, sampeyan, amarga, menyang, saiki, babagan, banjur, marang,
     kowe -- 28 entries that are absent from real Cirebonese and appear in 775-1,645
     Javanese documents each.
  3. lexicon_hints() is DONOR-TRIGGERED and capped at 10, so the genuine Cirebonese
     closed class never surfaces from encyclopedic Indonesian donors, and the hints
     that do surface are phrased as optional.

THE INTERVENTION. Stop asking the donor which words to suggest. Put a FIXED block of
genuine Cirebonese closed-class forms in every prompt and require them. The word list
is not hand-written: it is phase55's target_only entries, screened against real
Indonesian (an earlier pass without that screen ranked dan/pada/dari/untuk/tidak at the
top -- Indonesian words that look Cirebonese-only merely because they are rare in
Javanese), then curated to the closed class.

    base        production prompt, unchanged
    block       + mandatory closed-class block
    block_shot  + the block + two real Cirebonese passages as style exemplars

THE CIRCULARITY TRAP, AND HOW THIS AVOIDS IT. The obvious way to run this experiment
is to tell the model "write teng, not menyang" and then score it with a metric that
counts teng and menyang. That measures instruction-following, not language identity.
Two rules keep the metric honest:

  * The prompt NEVER names a Javanese word. The block is positive only -- here are
    Cirebonese forms, use them. So the entire Javanese half of jav_lean is held out,
    and a fall in Javanese marker hits cannot be the model obeying a prohibition.
  * Any injected word that also appears in phase53's Cirebonese marker list is dropped
    from the metric before scoring, and the drop is recorded. The check runs at
    startup and refuses to proceed silently.

So the primary metric is computed on markers the prompt has never mentioned. The rate
at which the model actually uses the injected words is reported too, but as a
MANIPULATION CHECK -- it says whether the instruction was followed, not whether it
worked.

WHAT A NULL WOULD MEAN. If the block moves usage but not jav_lean, then Cirebonese
identity is not carried by the closed class and the corpus problem is deeper than
vocabulary -- which would be worth knowing before anyone spends money regenerating.

NOTE ON s_lexicon AS A SIDE-EFFECT METRIC. It is reported, and it may well FALL, and
that is not evidence of harm: phase55 showed the score rises on Javanese text. A
Cirebonese-ward move should be expected to lower it. Pass rate is the one to watch,
because it gates the production corpus regardless of whether it is measuring the right
thing.

Writes: experiments/results/phase56_function_word_probe__<label>.json  (+ .jsonl raw)
"""
import argparse
import concurrent.futures as cf
import json
import math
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
PHASE53 = ROOT / "autoresearch/experiments/results/phase53_javanese_drift.json"
PHASE55_FW = ROOT / "autoresearch/experiments/results/phase55_cbn_function_words.json"
REAL_CBN = ROOT / "dataset/cpt/cbn_clean_v3_train"
PRICE_PROMPT, PRICE_COMPLETION = 0.03e-6, 0.17e-6
SEED = 5656

WORD = re.compile(r"[a-zàéèêëìíîïòóôõöùúûüñçăěĕîôû']+", re.I)

# CURATED FROM phase55's SCREENED LIST. Selection rule, applied in this order:
#   1. classed target_only against Javanese by phase55 (df ratio >= 8)
#   2. survives phase55's Indonesian screen (not 4x more Indonesian than Cirebonese)
#   3. the Indonesian gloss is a CLOSED-CLASS item -- pronoun, demonstrative, negator,
#      preposition, conjunction, question word, quantifier, degree or aspect adverb.
#      Content words (guru, raden, murid, ayam, sawah, langit) are dropped: the donor-
#      triggered hint path already reaches those, and the layer that never fires is the
#      grammatical one. phase36's human corrections are almost entirely this layer.
#
# DELIBERATE EXCLUSIONS, so they cannot look like oversights:
#   ning   -- df_jav 870 > df_cbn 425, and #72's annotators corrected ning -> teng.
#             Enforcing it would push output toward the form humans rejected.
#   sapa   -- df_jav 218 > df_cbn 108, and its dictionary gloss ("saking") is wrong.
#   iya    -- df_jav 159 > df_cbn 74; shared, so it discriminates nothing.
#   bae    -- kept, but its gloss in the dictionary is garbage ("nikune"); the gloss
#             below is corrected by hand to "saja", which is what the corpus shows.
BLOCK = [
    ("teng", "di"), ("sor", "bawah"), ("meng", "ke"),
    ("kula", "saya"), ("isun", "saya"), ("sira", "kamu/anda"),
    ("niki", "ini"), ("niku", "itu"),
    ("mboten", "tidak"), ("beli", "tidak"), ("langka", "tidak ada"),
    ("mawon", "saja"), ("bae", "saja"), ("cuma", "hanya"),
    ("maning", "lagi"), ("pisan", "sangat"), ("sedaya", "semua"),
    ("unggal", "setiap"), ("siweg", "sedang"),
    ("sareng", "dengan"), ("bari", "sambil/dengan"), ("kalian", "dengan"),
    ("lamun", "kalau"), ("napa", "apa"), ("punapa", "apa"),
    ("sinten", "siapa"), ("jare", "katanya"), ("kedah", "harus"),
    ("weruh", "tahu"), ("duwur", "tinggi"), ("batur", "teman"),
    ("umah", "rumah"), ("aran", "nama"), ("mangkat", "berangkat"),
    ("ayuh", "mari"), ("kakang", "kakak"),
]

BLOCK_CLAUSE_HEAD = (
    " WAJIB: gunakan bentuk kata Cirebon berikut, bukan padanan bahasa lain, "
    "setiap kali maknanya muncul dalam teks:"
)


def tokens(t):
    return WORD.findall((t or "").lower())


def build_system_block(lang, arm):
    base = e2.build_system(lang)
    if arm == "base":
        return base
    block = BLOCK_CLAUSE_HEAD + " " + "; ".join(f"{c} = {i}" for c, i in BLOCK) + "."
    marker = "ATURAN KETAT:"
    i = base.find(marker)
    return base[:i] + block.strip() + " " + base[i:] if i > 0 else base + block


def build_user_block(lang, donor, hints, arm, shots):
    """block_shot prepends two real Cirebonese passages as style exemplars. They are
    REAL corpus text, never generated text, so this cannot launder the generator's own
    output back into its prompt."""
    user = e2.build_user(lang, donor, hints)
    if arm != "block_shot" or not shots:
        return user
    ex = "\n\n".join(f"Contoh gaya bahasa Cirebon:\n{s}" for s in shots)
    return ex + "\n\n" + user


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


def load_markers():
    """phase53's balanced 23/23 discriminative vocabulary, with any marker the prompt
    injects removed. Returns (jav, cbn, dropped)."""
    d = json.loads(PHASE53.read_text())
    jav = list(d["vocab"]["jav_examples"])
    cbn = list(d["vocab"]["cbn_examples"])
    injected = {c for c, _ in BLOCK}
    # Drop on exact match AND on shared stem, because phase53's list carries inflected
    # forms (bature, bebasané) whose stems are in the block. A stem collision is not
    # proof of circularity, but keeping it would leave the objection unanswerable.
    dropped = []
    keep = []
    for w in cbn:
        hit = next((c for c in injected if w == c or w.startswith(c) or c.startswith(w)), None)
        (dropped.append({"marker": w, "collides_with": hit}) if hit else keep.append(w))
    jav_injected = [w for w in jav if w in injected]
    return jav, keep, dropped, jav_injected


def score_text(text, jav, cbn, injected):
    toks = tokens(text)
    tc = Counter(toks)
    jh = sum(tc[w] for w in jav)
    ch = sum(tc[w] for w in cbn)
    used = sum(1 for w in injected if tc[w])
    return jh, ch, used


def gen_one(client, model, arm, i, donor, budget, max_tokens, shots):
    if budget.exceeded():
        return None
    hints = lexicon_hints(donor, LANG, max_hints=10)
    system = build_system_block(LANG, arm)
    user = build_user_block(LANG, donor, hints, arm, shots)
    try:
        r = chat(client, system, user, seed=e2.seed_for(LANG, "A", "fw56", i),
                 model=model, max_tokens=max_tokens, temperature=1.0, top_p=0.95)
    except Exception as e:
        return {"i": i, "arm": arm, "error": f"{type(e).__name__}: {e}"}
    budget.add(r)
    text = (r["content"] or "").strip()
    rec = {"i": i, "arm": arm, "text": text, "n_words": len(text.split())}
    if len(text) >= e2.MIN_CHARS:
        ok, reason, label, prob = check_text(text, LANG)
        rec.update({"lid_ok": bool(ok), "lid_label": label,
                    "s_lexicon": round(s_lexicon_score(text, LANG), 4)})
        rec["passed"] = bool(ok) and rec["s_lexicon"] >= 0.15
    else:
        rec.update({"lid_ok": False, "passed": False, "too_short": True,
                    "s_lexicon": 0.0})
    return rec


def two_prop_z(k1, n1, k2, n2):
    if not n1 or not n2:
        return None
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return None
    z = (p1 - p2) / se
    return round(z, 3), round(2 * 0.5 * math.erfc(abs(z) / math.sqrt(2)), 4)


def sign_test(wins, losses):
    """Two-sided exact binomial at p=0.5 on the donors where the arms differ."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return round(min(1.0, 2 * tail), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["openrouter", "local"], default="openrouter")
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--budget", type=float, default=0.20)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jav, cbn, dropped, jav_injected = load_markers()
    if jav_injected:
        raise SystemExit(f"CIRCULARITY: the block names Javanese markers {jav_injected}. "
                         "The prompt must be positive-only.")
    print(f"metric: {len(jav)} javanese markers (all held out), "
          f"{len(cbn)} cirebonese markers after dropping {len(dropped)} for collision")
    if dropped:
        print("  dropped: " + ", ".join(f"{d['marker']}~{d['collides_with']}" for d in dropped))
    print(f"block: {len(BLOCK)} closed-class forms")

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
    out = ROOT / f"autoresearch/experiments/results/phase56_function_word__{label}.json"
    raw = ROOT / f"autoresearch/experiments/results/phase56_function_word__{label}.jsonl"

    pool = json.loads(POOL_PATH.read_text())
    rng = random.Random(SEED)
    donors = [pool[j]["text"] for j in rng.sample(range(len(pool)), args.n)]
    del pool

    # Style exemplars: two real Cirebonese passages of moderate length. Real corpus
    # text only -- generated text in the prompt would launder the model's own output.
    from datasets import load_from_disk
    real = load_from_disk(str(REAL_CBN))
    col = "text" if "text" in real.column_names else real.column_names[0]
    cand = [t for t in real.select(range(min(400, len(real))))[col]
            if 300 <= len(t) <= 900]
    shots = random.Random(SEED + 1).sample(cand, 2) if len(cand) >= 2 else []
    print(f"style exemplars: {len(shots)} real Cirebonese passages")

    arms = ("base", "block", "block_shot")
    plan = [(arm, k, d) for k, d in enumerate(donors) for arm in arms]
    print(f"donors {len(donors)}, requests {len(plan)}")
    if args.backend == "openrouter":
        est = len(plan) * (900 * PRICE_PROMPT + args.max_tokens * PRICE_COMPLETION)
        print(f"rough cost estimate ${est:.3f}, cap ${args.budget:.2f}")
    if args.dry_run:
        print("\n--- block system prompt (tail) ---\n"
              + build_system_block(LANG, "block")[-900:])
        return

    budget = Budget(args.budget)
    client = get_client(base_url)
    rows = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(gen_one, client, model, arm, k, d, budget, args.max_tokens, shots)
                for arm, k, d in plan]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            if r:
                rows.append(r)
            if n % 30 == 0:
                print(f"  {n}/{len(plan)}  spent ${budget.spent:.4f}", flush=True)

    injected = [c for c, _ in BLOCK]
    for r in rows:
        if r.get("error"):
            continue
        jh, ch, used = score_text(r["text"], jav, cbn, injected)
        r.update({"jav_hits": jh, "cbn_hits": ch, "injected_used": used})
    with open(raw, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    per_arm = {}
    for arm in arms:
        a = [r for r in rows if r["arm"] == arm and not r.get("error")]
        jh = sum(r["jav_hits"] for r in a)
        ch = sum(r["cbn_hits"] for r in a)
        npass = sum(1 for r in a if r.get("passed"))
        per_arm[arm] = {
            "n": len(a),
            "n_error": sum(1 for r in rows if r["arm"] == arm and r.get("error")),
            "jav_hits": jh, "cbn_hits": ch,
            "jav_lean": round(jh / (jh + ch), 4) if (jh + ch) else None,
            "docs_with_marker": sum(1 for r in a if r["jav_hits"] + r["cbn_hits"] > 0),
            "pass_rate": round(npass / len(a), 4) if a else None,
            "n_passed": npass,
            "mean_s_lexicon": round(statistics.mean([r.get("s_lexicon", 0) for r in a]), 4) if a else None,
            "median_words": statistics.median([r["n_words"] for r in a]) if a else None,
            "mean_injected_used": round(statistics.mean([r["injected_used"] for r in a]), 2) if a else None,
        }

    # PAIRED on donor, because the arms share donors and an unpaired comparison would
    # be vulnerable to exactly the attrition asymmetry that inverted phase50.
    paired = {}
    by = {(r["arm"], r["i"]): r for r in rows if not r.get("error")}
    for arm in ("block", "block_shot"):
        w = l = t = 0
        for k in range(len(donors)):
            a, b = by.get(("base", k)), by.get((arm, k))
            if not a or not b:
                continue
            da = a["jav_hits"] + a["cbn_hits"]
            db = b["jav_hits"] + b["cbn_hits"]
            if not da or not db:
                continue
            la, lb = a["jav_hits"] / da, b["jav_hits"] / db
            if lb < la:
                w += 1
            elif lb > la:
                l += 1
            else:
                t += 1
        paired[arm] = {"donors_compared": w + l + t, "more_cirebonese": w,
                       "more_javanese": l, "tied": t, "sign_test_p": sign_test(w, l)}

    res = {
        "exp": "phase56_function_word_probe",
        "question": ("does a fixed mandatory closed-class block move generation from "
                     "Javanese toward Cirebonese, measured on markers the prompt never "
                     "names?"),
        "backend": args.backend, "model": model,
        "n_requests": len(plan), "n_rows": len(rows),
        "spend_usd": round(budget.spent, 4),
        "block": [{"cbn": c, "idn": i} for c, i in BLOCK],
        "metric": {"jav_markers": jav, "cbn_markers": cbn,
                   "dropped_for_collision": dropped,
                   "held_out": "no javanese marker appears in the prompt"},
        "anchors_phase53": {"real_cirebonese": 0.0125, "real_javanese": 1.0,
                            "armC_corpus": 0.9964},
        "per_arm": per_arm,
        "paired_by_donor": paired,
        "pass_rate_test": {
            arm: two_prop_z(per_arm[arm]["n_passed"], per_arm[arm]["n"],
                            per_arm["base"]["n_passed"], per_arm["base"]["n"])
            for arm in ("block", "block_shot")},
    }

    b = per_arm["base"]["jav_lean"]
    for arm in ("block", "block_shot"):
        v = per_arm[arm]["jav_lean"]
        moved = (b - v) if (b is not None and v is not None) else None
        res.setdefault("verdict", {})[arm] = {
            "jav_lean": v, "base": b, "moved_toward_cirebonese": round(moved, 4) if moved else None,
            "manipulation_check_words_used": per_arm[arm]["mean_injected_used"],
            "reading": ("instruction followed but language unchanged -- identity is not "
                        "carried by the closed class"
                        if (per_arm[arm]["mean_injected_used"] or 0) >= 2
                        and (moved or 0) < 0.05 else
                        "moved toward Cirebonese" if (moved or 0) >= 0.05 else
                        "instruction not followed -- rerun before concluding"
                        if (per_arm[arm]["mean_injected_used"] or 0) < 2 else "no change"),
        }

    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\n{'arm':12s}{'n':>5s}{'jav_lean':>10s}{'jav':>7s}{'cbn':>7s}"
          f"{'pass':>8s}{'s_lex':>8s}{'block words':>13s}")
    for arm in arms:
        p = per_arm[arm]
        print(f"{arm:12s}{p['n']:>5d}"
              f"{(p['jav_lean'] if p['jav_lean'] is not None else float('nan')):>10.4f}"
              f"{p['jav_hits']:>7d}{p['cbn_hits']:>7d}"
              f"{(p['pass_rate'] or 0):>8.3f}{(p['mean_s_lexicon'] or 0):>8.4f}"
              f"{(p['mean_injected_used'] or 0):>13.2f}")
    print(f"\nanchors: real cirebonese 0.0125 | armC corpus 0.9964 | real javanese 1.0")
    for arm, d in paired.items():
        print(f"  paired {arm:11s} more-cirebonese {d['more_cirebonese']} / "
              f"more-javanese {d['more_javanese']} / tied {d['tied']}  p={d['sign_test_p']}")
    for arm, d in (res.get("verdict") or {}).items():
        print(f"  {arm:11s} {d['reading']}")
    print(f"\nspend ${budget.spent:.4f}\nPHASE56 COMPLETE")


if __name__ == "__main__":
    main()
