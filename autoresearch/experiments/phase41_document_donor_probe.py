#!/usr/bin/env python
"""Phase 41 (#68 clamp 2): does a DOCUMENT donor let Arm A's output track its source?

THE QUESTION THIS SETTLES. SS8i measured donor->output length correlation: Arm C
0.589 (a translator inherits its source), Arm A 0.003 (statistically independent).
SS8j showed Arm A's length is controllable by prompt but did NOT show it can track a
source -- bands were assigned at random, so the band drove length, not the donor.
Phase 40 then rebuilt the missing link: all 840,254 exemplars now carry the index of
the source document they were chunked out of, with 9.08x more words at the median.

So the remaining question is whether Arm A's independence from its donor was a
property of GAP GUIDANCE or merely of the donor being a 300-character fragment with
no length signal to track. This probe answers exactly that and nothing else.

DESIGN. Paired, same exemplars, same seeds, same prompt, ONE thing different -- what
the model is shown as context:

    chunk   the 300-char stored exemplar   (what production has always used)
    doc     the source document it came from, up to --max-doc-words

Both arms use a length-neutral instruction that asks the model to match the scope of
its source, rather than the production "4-8 kalimat" clause. That clause is held out
of BOTH arms deliberately: leaving it in would clamp both and guarantee r near zero,
which would tell us nothing about the donor.

WHAT COUNTS AS AN ANSWER.
  r stays near 0.003        -> the donor was never the constraint; Arm A cannot be
                               made to track a source, and clamp 2 is a dead end.
  r moves toward 0.589      -> the fragment WAS the constraint, and the document pool
                               built in phase 40 is the fix. A full regeneration
                               becomes worth costing.

Quality is scored with the same LID + s_lexicon the production corpus used, because a
longer donor could easily drag output off-language, and a length win bought with a
collapse in pass rate is not a win.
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
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

from datasets import load_from_disk  # noqa: E402
import e2_generate as e2  # noqa: E402
import llm_client  # noqa: E402
from llm_client import get_client, chat  # noqa: E402
from lexicon_utils import s_lexicon_score, lexicon_hints  # noqa: E402
from lid_utils import check_text  # noqa: E402

LANG = "cirebonese"
MODEL = "openai/gpt-oss-120b"
BASE_URL = "https://openrouter.ai/api/v1"
POOL_DOCS = ROOT / "autoresearch/exp/cache/gap_exemplar_pool_cbn_docs.json"
SRC = ROOT / "dataset/id_hq/id_hq_data_dedup_filtered"
OUT = ROOT / "autoresearch/experiments/results/phase41_document_donor_probe.json"
RAW = ROOT / "autoresearch/experiments/results/phase41_document_donor_probe.jsonl"
PRICE_PROMPT, PRICE_COMPLETION = 0.03e-6, 0.17e-6
SEED = 9191

# Length-neutral. Replaces the production "SATU paragraf pendek (4-8 kalimat)" in
# BOTH arms so the donor is the only thing that varies.
SYSTEM_TMPL = (
    "Kamu adalah penulis bahasa {name} yang mahir dan asli. Tugasmu: menulis teks "
    "HANYA dalam bahasa {name} tentang topik yang sama dengan teks Indonesia yang "
    "diberikan sebagai konteks. Sesuaikan panjang dan struktur tulisanmu dengan "
    "cakupan teks sumber: kalau sumbernya pendek tulis pendek, kalau sumbernya "
    "panjang dan berbagai bagian tulislah teks panjang yang utuh. Jangan "
    "menerjemahkan kalimat demi kalimat; tulis konten baru dengan gaya alami dan "
    "bervariasi. ATURAN KETAT: keluarkan HANYA teks dalam bahasa tersebut, tanpa "
    "penjelasan, tanpa judul, tanpa markdown, tanpa terjemahan ke bahasa Indonesia, "
    "tanpa daftar pilihan, tanpa proses berpikir/penalaran sebelum jawabannya."
)


def words(t):
    return len((t or "").split())


def pearson(xs, ys):
    if len(xs) < 3:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    return round(num / (dx * dy), 4) if dx and dy else None


def spread(xs):
    xs = [x for x in xs if x > 0]
    if len(xs) < 2:
        return {}
    m, sd = statistics.mean(xs), statistics.pstdev(xs)
    return {"n": len(xs), "mean": round(m, 1), "median": statistics.median(xs),
            "sd": round(sd, 1), "cv": round(sd / m, 4) if m else None,
            "min": min(xs), "max": max(xs)}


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


def gen_one(client, arm, i, donor, budget, max_tokens):
    if budget.exceeded():
        return None
    hints = lexicon_hints(donor[:2000], LANG, max_hints=10)
    system = SYSTEM_TMPL.format(name=e2.LANG_NAME[LANG])
    hint_str = "; ".join(f"{a} -> {b}" for a, b in hints) if hints else "(tidak ada)"
    user = ("Teks Indonesia (untuk konteks topik saja, JANGAN diterjemahkan "
            f"langsung):\n{donor}\n\nKosakata bantu: {hint_str}\n\nTulis teksnya sekarang:")
    try:
        r = chat(client, system, user, seed=e2.seed_for(LANG, "A", "doc41", i),
                 model=MODEL, max_tokens=max_tokens, temperature=1.0, top_p=0.95)
    except Exception as e:
        return {"i": i, "arm": arm, "error": f"{type(e).__name__}: {e}"}
    budget.add(r)
    text = (r["content"] or "").strip()
    rec = {"i": i, "arm": arm, "donor_words": words(donor),
           "n_words": words(text), "finish": r.get("finish_reason"),
           "text": text[:4000]}
    if len(text) >= e2.MIN_CHARS:
        ok, _reason, _label, _p = check_text(text, LANG)
        rec["lid_ok"] = bool(ok)
        rec["s_lexicon"] = round(s_lexicon_score(text, LANG), 4)
        rec["passed"] = bool(ok) and rec["s_lexicon"] >= 0.15
    else:
        rec.update({"lid_ok": False, "passed": False, "too_short": True})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--budget", type=float, default=1.00)
    ap.add_argument("--max-tokens", type=int, default=2500)
    ap.add_argument("--max-doc-words", type=int, default=900)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    print("loading document-linked pool ...", flush=True)
    pool = json.loads(POOL_DOCS.read_text())
    ds = load_from_disk(str(SRC))
    rng = random.Random(SEED)
    # Bias toward exemplars whose source document is substantially longer than the
    # chunk -- if the document adds nothing, the arms are identical and the probe
    # measures nothing.
    cand = [p for p in pool if p.get("doc_words", 0) >= 150]
    picks = rng.sample(cand, min(args.n, len(cand)))
    print(f"  pool {len(pool):,}, candidates with doc>=150 words {len(cand):,}, "
          f"sampled {len(picks)}")

    plan = []
    for k, p in enumerate(picks):
        doc = " ".join(ds[p["doc_index"]]["text"].split()[:args.max_doc_words])
        plan.append(("chunk", k, p["text"]))
        plan.append(("doc", k, doc))
    dw = {"chunk": [words(d) for a, _, d in plan if a == "chunk"],
          "doc": [words(d) for a, _, d in plan if a == "doc"]}
    print(f"  donor words -- chunk median {statistics.median(dw['chunk'])}, "
          f"doc median {statistics.median(dw['doc'])}")
    est = sum(words(d) * 1.5 for _, _, d in plan) * PRICE_PROMPT \
        + len(plan) * 400 * PRICE_COMPLETION
    print(f"  requests {len(plan)}, rough cost ${est:.3f}, cap ${args.budget:.2f}")
    if args.dry_run:
        print("\n--- system ---\n" + SYSTEM_TMPL.format(name=e2.LANG_NAME[LANG]))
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
    os.environ.setdefault("AUTORESEARCH_LLM_REASONING", "low")

    budget = Budget(args.budget)
    client = get_client(BASE_URL)
    rows = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(gen_one, client, a, i, d, budget, args.max_tokens)
                for a, i, d in plan]
        for n, f in enumerate(cf.as_completed(futs), 1):
            v = f.result()
            if v:
                rows.append(v)
            if n % 40 == 0:
                print(f"  {n}/{len(plan)}  spent ${budget.spent:.4f}", flush=True)
    with open(RAW, "w", encoding="utf-8") as fh:
        for v in rows:
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")

    ok = [v for v in rows if not v.get("error")]
    res = {"exp": "phase41_document_donor_probe", "model": MODEL,
           "n_requests": len(plan), "n_ok": len(ok),
           "n_error": len(rows) - len(ok), "spend_usd": round(budget.spent, 4),
           "baseline": {"armA_production_r": 0.0032, "armC_r": 0.5894,
                        "armA_production_cv": 0.2243}}
    for arm in ("chunk", "doc"):
        rs = [v for v in ok if v["arm"] == arm]
        if not rs:
            continue
        res[arm] = {
            "donor": spread([v["donor_words"] for v in rs]),
            "output": spread([v["n_words"] for v in rs]),
            "r_donor_to_output": pearson([v["donor_words"] for v in rs],
                                         [v["n_words"] for v in rs]),
            "pass_rate": round(sum(1 for v in rs if v.get("passed")) / len(rs), 4),
            "truncated": sum(1 for v in rs if v.get("finish") == "length"),
        }
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\nspend ${budget.spent:.4f}  ok {len(ok)}  errors {res['n_error']}")
    print(f"{'arm':7s} {'donor med':>10s} {'out med':>8s} {'out cv':>7s} "
          f"{'out max':>8s} {'r(donor)':>9s} {'pass':>6s} {'trunc':>6s}")
    for arm in ("chunk", "doc"):
        a = res.get(arm)
        if not a:
            continue
        print(f"{arm:7s} {a['donor']['median']:>10.0f} {a['output']['median']:>8.0f} "
              f"{a['output']['cv']:>7.3f} {a['output']['max']:>8d} "
              f"{str(a['r_donor_to_output']):>9s} {a['pass_rate']:>6.3f} "
              f"{a['truncated']:>6d}")
    print("\nreference: Arm C r=0.5894 | Arm A production r=0.0032, cv=0.2243")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
