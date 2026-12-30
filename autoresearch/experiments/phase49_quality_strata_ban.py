#!/usr/bin/env python
"""Phase 49 (#73 preparation): can we stratify a corpus by quality WITHOUT paying
a judge for every document?

THE TASK #73 ACTUALLY NEEDS. "Does data quality matter downstream?" is answered by
training matched-token corpora built from the best and worst halves of the same
synthetic pool. That requires a quality label on EVERY document. We have a validated
judge (phase39: gemini-3.7-flash, kappa 0.4588 against a human ceiling of 0.4742, zero
BAD<->GOOD confusions) but running it over a corpus is a per-document cost that scales
with the corpus, which is exactly the thing #73 wants to scale.

SO THIS BUYS LABELS ONCE AND ASKS WHETHER THEY CAN BE PREDICTED FOR FREE.
Judge a random sample, then test whether cheap features already sitting in the
generation records -- s_lexicon, LID probability, length, Indonesian carry-over rate,
repetition -- predict the judge's verdict well enough to stratify the remaining
documents at zero marginal cost.

  outcome A (proxy works)   stratify all 12,000 docs for free; #73's training cells
                            can be built immediately.
  outcome B (proxy fails)   #73 on Balinese costs a judge call per document. That is
                            a real number to put in front of the user, not a blocker
                            to discover halfway through.

WHY BALINESE AND NOT CIREBONESE. The judge is only validated on Balinese. #25 tried to
transfer it to Cirebonese and failed outright -- 56.0% acceptable where humans said
98.3% -- and the ordering diagnostic came back at Spearman 0.037, which killed the idea
of rescuing it by moving the threshold. Until phase50 says otherwise, Balinese is the
only language where a quality number means anything.

THE PRIOR IS THAT THE PROXY FAILS, AND THAT IS WHY IT IS WORTH MEASURING.
#25 already showed the gate we HAVE been trusting -- s_lexicon plus GlotLID -- does not
track human judgement: r about 0.12-0.17, and on Balinese it ranked BAD text ABOVE
GOOD. This asks the sharper question: not "does s_lexicon alone work" (it does not) but
"does ANY combination of the free features work". A negative answer is worth having
explicitly, because it is the justification for spending judge money at scale.

GUARDS AGAINST FOOLING OURSELVES:
  1. HELD-OUT SPLIT. The proxy is fitted on 70% and scored on the other 30%. An
     in-sample AUC on six features and a few hundred rows would be meaningless.
  2. BASELINE RATE REPORTED. If the corpus is 85% acceptable, a model that always says
     "acceptable" scores 85% accuracy. AUC is the headline for that reason, and the
     majority-class rate is printed next to it.
  3. THE DECISION METRIC IS SEPARATION, NOT AUC. What #73 needs is that the top and
     bottom strata differ in true quality. So the proxy is used to pick the top and
     bottom 25% of the HELD-OUT rows, and the judge-measured acceptable rate of those
     two strata is reported. That gap -- not AUC -- is what would survive into training.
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

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))

import llm_client  # noqa: E402
from llm_client import get_client, chat  # noqa: E402

JUDGE = "google/gemini-3.7-flash"
BASE_URL = "https://openrouter.ai/api/v1"
CORPUS = ROOT / "autoresearch/exp/cache/gen_ban_A_filtered_v1.jsonl"
OUT = ROOT / "autoresearch/experiments/results/phase49_quality_strata_ban.json"
RAW = ROOT / "autoresearch/experiments/results/phase49_quality_strata_ban_raw.jsonl"
LEVELS = ["BAD", "OK", "GOOD"]

# Indonesian words with attested Balinese replacements, from #72's annotation mining.
# Same list phase48 scores its carry-over metric on, kept in sync deliberately: this
# is the one hand-built feature, and it encodes Balinese's dominant error class.
IDN_MARKERS = ["tahun", "dalam", "dirilis", "sekarang", "pertama", "disebut",
               "sedang", "oleh", "dengan", "didirikan", "hal", "badan", "nama",
               "sebuah", "adalah", "yang", "untuk", "pada", "dari", "ini", "itu",
               "akan", "telah", "juga", "dapat", "tidak"]

# The rubric is phase39's, verbatim -- the calibration numbers only transfer if the
# instrument is unchanged. Editing this invalidates kappa 0.4588.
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
            "acceptable": bool(d.get("acceptable")),
            "reason": str(d.get("reason", ""))[:120]}


def features(rec):
    """Everything computable from a generation record for free."""
    text = rec.get("text") or ""
    words = text.lower().split()
    n = len(words) or 1
    uniq = len(set(words))
    idn = sum(1 for w in words if re.sub(r"\W+", "", w) in IDN_MARKERS)
    # longest run of an immediately repeated token, a cheap degeneracy signal
    rep, best, prev = 1, 1, None
    for w in words:
        rep = rep + 1 if w == prev else 1
        best = max(best, rep)
        prev = w
    return {
        "s_lexicon": float(rec.get("s_lexicon") or 0.0),
        "lid_prob": float(rec.get("lid_prob") or 0.0),
        "n_words": float(n),
        "ttr": uniq / n,
        "idn_rate": idn / n,
        "mean_word_len": sum(len(w) for w in words) / n,
        "max_repeat_run": float(best),
        "completion_tokens": float(rec.get("completion_tokens") or 0),
    }


FEATURE_NAMES = ["s_lexicon", "lid_prob", "n_words", "ttr", "idn_rate",
                 "mean_word_len", "max_repeat_run", "completion_tokens"]


def judge_one(client, item, budget, max_tokens):
    if budget.exceeded():
        return None
    user = (f"Indonesian source:\n{item['src'][:2500]}\n\n"
            f"Balinese text to rate:\n{item['hyp'][:2500]}\n\nRate it.")
    try:
        r = chat(client, SYSTEM, user, seed=item["seed"], model=JUDGE,
                 max_tokens=max_tokens, temperature=0.0)
    except Exception as e:
        return {"id": item["id"], "error": f"{type(e).__name__}: {e}"}
    budget.add(r)
    p = parse_reply(r.get("content") or "")
    return {"id": item["id"], "finish": r.get("finish_reason"),
            "feat": item["feat"],
            **(p or {"level": None, "acceptable": None, "reason": "UNPARSED"})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1400)
    ap.add_argument("--budget", type=float, default=1.00)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--price", default="0.10,0.40")
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    pp, pc = [float(x) * 1e-6 for x in args.price.split(",")]

    corpus = [json.loads(l) for l in CORPUS.open(encoding="utf-8")]
    corpus = [r for r in corpus if (r.get("text") or "").strip()]
    rng = random.Random(4949)
    sample = rng.sample(corpus, min(args.n, len(corpus)))
    items = []
    for r in sample:
        h = hashlib.sha1((r.get("text") or "").encode()).hexdigest()
        items.append({"id": "it_" + h[:16], "src": r.get("exemplar") or "",
                      "hyp": r["text"], "feat": features(r),
                      "seed": int(h[:8], 16) % (2 ** 31)})

    print(f"corpus {CORPUS.name}: {len(corpus)} docs")
    print(f"judged sample: {len(items)}  judge {JUDGE}")
    print(f"features: {FEATURE_NAMES}")
    est = len(items) * (1400 * pp + 80 * pc)
    print(f"rough cost estimate ${est:.3f}, hard cap ${args.budget:.2f}")
    if args.dry_run:
        print("\n--- system prompt ---\n" + SYSTEM)
        print("\n--- example features ---\n" + json.dumps(items[0]["feat"], indent=2))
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
    # The gpt-oss provider pin returns no endpoints for the Gemini route.
    os.environ.pop("AUTORESEARCH_LLM_PROVIDERS", None)
    llm_client.HOSTED_PROVIDERS = []
    os.environ.setdefault("AUTORESEARCH_LLM_REASONING", "low")

    budget = Budget(args.budget, pp, pc)
    client = get_client(BASE_URL)
    rows = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(judge_one, client, it, budget, args.max_tokens)
                for it in items]
        for n, f in enumerate(cf.as_completed(futs), 1):
            v = f.result()
            if v:
                rows.append(v)
            if n % 100 == 0:
                print(f"  {n}/{len(items)}  spent ${budget.spent:.4f}", flush=True)
    with open(RAW, "w", encoding="utf-8") as fh:
        for v in rows:
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")

    ok = [v for v in rows if not v.get("error") and v.get("level")]
    n_acc = sum(1 for v in ok if v["acceptable"])
    lo, hi = wilson(n_acc, len(ok))
    res = {"exp": "phase49_quality_strata_ban", "judge": JUDGE,
           "corpus": CORPUS.name, "corpus_docs": len(corpus),
           "spend_usd": round(budget.spent, 4),
           "calibration": {"source": "phase39 (Balinese gold, #71)",
                           "kappa": 0.4588, "human_ceiling": 0.4742,
                           "bad_recall": 0.637},
           "judged": {"requested": len(items), "returned": len(rows),
                      "parsed": len(ok), "unparsed": len(rows) - len(ok),
                      "acceptable": n_acc,
                      "acceptable_rate": round(n_acc / len(ok), 4) if ok else None,
                      "wilson95": [lo, hi],
                      "distribution": dict(Counter(v["level"] for v in ok))}}

    # ---- can the free features predict the paid label? ----
    if len(ok) >= 200:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.preprocessing import StandardScaler

        X = np.array([[v["feat"][k] for k in FEATURE_NAMES] for v in ok], float)
        y = np.array([0 if v["acceptable"] else 1 for v in ok])  # 1 = BAD
        idx = list(range(len(ok)))
        random.Random(777).shuffle(idx)
        cut = int(len(idx) * args.train_frac)
        tr, te = idx[:cut], idx[cut:]

        per_feat = {}
        for j, name in enumerate(FEATURE_NAMES):
            try:
                a = roc_auc_score(y[te], X[te, j])
            except ValueError:
                a = None
            # report the stronger orientation, and say which way it points
            per_feat[name] = {"auc": round(a, 4) if a is not None else None,
                              "auc_abs": round(max(a, 1 - a), 4) if a is not None else None}

        note = None
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
            multi_auc, strata = None, None
            note = ("only one class present in a split -- the corpus is too uniformly "
                    "rated for a proxy to be fitted or tested")
        else:
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced")
            clf.fit(sc.transform(X[tr]), y[tr])
            p_bad = clf.predict_proba(sc.transform(X[te]))[:, 1]
            multi_auc = round(roc_auc_score(y[te], p_bad), 4)
            # THE DECISION METRIC: pick top/bottom quartile by the proxy and ask what
            # the judge actually said about each stratum.
            order = np.argsort(p_bad)          # ascending predicted badness
            q = max(1, len(order) // 4)
            best_i, worst_i = order[:q], order[-q:]
            acc_best = float(1 - y[te][best_i].mean())
            acc_worst = float(1 - y[te][worst_i].mean())
            strata = {
                "quartile_n": int(q),
                "proxy_best_quartile_acceptable_rate": round(acc_best, 4),
                "proxy_worst_quartile_acceptable_rate": round(acc_worst, 4),
                "separation": round(acc_best - acc_worst, 4),
                "coefficients": {k: round(float(c), 4)
                                 for k, c in zip(FEATURE_NAMES, clf.coef_[0])},
            }
        base_rate = round(max(y.mean(), 1 - y.mean()), 4)
        res["proxy"] = {
            "n_train": len(tr), "n_test": len(te),
            "majority_class_rate": base_rate,
            "per_feature_auc_heldout": per_feat,
            "multivariate_auc_heldout": multi_auc,
            "strata": strata, "note": note,
        }

    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    j = res["judged"]
    print(f"\nspend ${budget.spent:.4f}")
    print(f"\nCORPUS QUALITY ({CORPUS.name}, {len(corpus)} docs, "
          f"{j['parsed']} judged)")
    print(f"  acceptable {j['acceptable_rate']:.1%}  95% CI {j['wilson95']}")
    print(f"  distribution {j['distribution']}")
    p = res.get("proxy")
    if p:
        print(f"\nCAN FREE FEATURES PREDICT IT?  (held-out n={p['n_test']}, "
              f"majority class {p['majority_class_rate']:.1%})")
        print(f"  {'feature':18s} {'AUC':>7s} {'|AUC|':>7s}")
        for k, v in sorted(p["per_feature_auc_heldout"].items(),
                           key=lambda kv: -(kv[1]["auc_abs"] or 0)):
            print(f"  {k:18s} {str(v['auc']):>7s} {str(v['auc_abs']):>7s}")
        print(f"  multivariate held-out AUC: {p['multivariate_auc_heldout']}")
        s = p.get("strata")
        if s:
            print(f"\n  THE NUMBER #73 NEEDS -- judge-measured acceptable rate of the "
                  f"strata the proxy picks:")
            print(f"    proxy-best quartile   {s['proxy_best_quartile_acceptable_rate']:.1%}")
            print(f"    proxy-worst quartile  {s['proxy_worst_quartile_acceptable_rate']:.1%}")
            print(f"    separation            {s['separation']:+.1%}")
            if s["separation"] < 0.15:
                print("    -> TOO SMALL to build #73's contrast on. Stratifying this "
                      "corpus needs a judge call per document.")
            else:
                print("    -> usable. #73 can stratify the full corpus for free.")
        if p.get("note"):
            print(f"  NOTE: {p['note']}")
    print(f"\nwrote {OUT}")
    print("PHASE49 COMPLETE")


if __name__ == "__main__":
    main()
