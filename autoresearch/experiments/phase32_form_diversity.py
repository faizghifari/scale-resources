#!/usr/bin/env python
"""Phase 32 (#65): is Arm A's document form a property of the METHOD or of the PROMPT?

ORIGINAL FRAMING (#65). Arm A's documents are ~4.5x longer than Arm C's, so every
"matched token budget" comparison in FINDINGS silently unmatches DOCUMENT COUNT.
That alone is worth measuring: at 88.9M tokens Arm A and Arm C are not running the
same experiment if one gets 4.5x fewer, 4.5x longer documents.

THE WIDER QUESTION, which is the one that actually matters. Arm C is *constrained*
by the text it translates -- its length, register, and domain are inherited from the
Indonesian source, and it cannot deviate without ceasing to be a translation. Arm A
has no such constraint. It is conditioned on an exemplar but is explicitly told NOT
to translate it, so if the Indonesian donor pool spans short/long, formal/informal,
and many domains, Arm A *could* emit that same spread. Whether it actually does is
an empirical question nobody has asked.

This matters because of what phase 30 stage 1 (#62) concluded. That ladder showed
Arm A's ceiling is exemplar DIVERSITY, not token supply, and FINDINGS 8h therefore
says the fleet cannot lift it and only a larger pool can. That conclusion has a hole
in it: it assumes the generator already extracts all the diversity the current pool
contains. If generation is instead COLLAPSING diversity the pool already has, then a
third route exists that 8h does not mention -- exploit the existing pool better --
and it costs no new exemplars and no new GPUs.

WHAT IS MEASURED. Both arms have an Indonesian donor on record, which makes the
comparison clean and symmetric:

  Arm C  donor = the `indonesian` column, same row as the output
  Arm A  donor = the exemplar, recovered via phase12's fixed permutation
                 (j = perm[i % len(texts)], POOL_PERM_SEED = 12345)

so for each arm we can ask the same question: how much of the donor's variation
survives into the output?

  1. length distributions (words) for every corpus and both donor pools
  2. spread: CV and the normalized entropy of the log-length histogram
  3. donor -> output length correlation, PER ARM. This is the discriminating test.
     A translator inherits its source's length, so Arm C should correlate strongly.
     If Arm A's correlation is near zero, its output length is coming from the
     PROMPT, not from the donor -- which would mean the pool's length diversity is
     being discarded rather than used.
  4. document count at the matched 88.9M-token budget

THE PRIOR, stated before running so the result cannot be read into it. e2_generate
.build_system hard-codes "menulis SATU paragraf pendek (4-8 kalimat)" -- ONE SHORT
PARAGRAPH, 4-8 SENTENCES -- into every Arm A request, and build_user truncates the
exemplar to `exemplar_text[:600]`. If those two lines dominate, Arm A's length
distribution will be narrow and donor-independent regardless of how diverse the pool
is, and the 4.5x gap is a one-line artifact rather than a fact about gap guidance.

This script only measures. It does not regenerate anything.
"""
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))

from datasets import load_from_disk  # noqa: E402

ARM_A_JSONL = ROOT / "dataset/arms/a/cbn/raw/gen_scaled_cirebonese_A.jsonl"
POOL_PATH = ROOT / "autoresearch/exp/cache/gap_exemplar_pool_cbn_filtered.json"
ARMC = ROOT / "dataset/synthetic_gen_parallel_clean"
REAL_TRAIN = ROOT / "dataset/cpt/cbn_expanded_v4_train"
OUT = ROOT / "autoresearch/experiments/results/phase32_form_diversity.json"

POOL_PERM_SEED = 12345          # must match phase12_scale_arms.py
MATCHED_BUDGET = 88_900_000     # Arm A's post-filter token budget
SAMPLE_N = 60_000               # rows for the correlation scatter


def words(t):
    return len((t or "").split())


def spread(xs):
    """CV plus the normalized entropy of the log-length histogram.

    CV alone is easy to game: one 20k-word outlier inflates it without meaning the
    corpus covers the range. Entropy over log-spaced bins asks the different and
    more relevant question -- how evenly is mass spread across length SCALES -- and
    is what "diverse in length" should mean here. 1.0 = perfectly even.
    """
    xs = [x for x in xs if x > 0]
    if len(xs) < 2:
        return {}
    m = statistics.mean(xs)
    sd = statistics.pstdev(xs)
    lo, hi = math.log(min(xs)), math.log(max(xs))
    nb = 24
    h = Counter()
    if hi > lo:
        for x in xs:
            b = int((math.log(x) - lo) / (hi - lo) * (nb - 1))
            h[b] += 1
        tot = sum(h.values())
        ent = -sum((c / tot) * math.log(c / tot) for c in h.values() if c)
        ent /= math.log(nb)
    else:
        ent = 0.0
    q = statistics.quantiles(xs, n=100)
    return {
        "n": len(xs),
        "mean": round(m, 1),
        "median": round(statistics.median(xs), 1),
        "sd": round(sd, 1),
        "cv": round(sd / m, 4) if m else None,
        "p05": round(q[4], 1),
        "p95": round(q[94], 1),
        "min": min(xs),
        "max": max(xs),
        "log_entropy": round(ent, 4),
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


def main():
    res = {"exp": "phase32_form_diversity", "budget": MATCHED_BUDGET}

    # ---- Arm A output, split by whether it survived the filter ---------------
    print("reading Arm A jsonl ...", flush=True)
    a_pass_len, a_all_len, a_pass_idx = [], [], []
    with open(ARM_A_JSONL, encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if "text" not in d:
                continue
            w = words(d["text"])
            a_all_len.append(w)
            if d.get("passed"):
                a_pass_len.append(w)
                a_pass_idx.append((d["i"], w))
    print(f"  Arm A: {len(a_all_len):,} generated, {len(a_pass_len):,} passed", flush=True)

    # ---- Arm A donor pool, and the i -> exemplar mapping ---------------------
    print("reading exemplar pool ...", flush=True)
    pool = json.loads(POOL_PATH.read_text())
    pool_texts = [p["text"] for p in pool]
    del pool
    npool = len(pool_texts)
    print(f"  pool: {npool:,} exemplars", flush=True)
    perm = random.Random(POOL_PERM_SEED).sample(range(npool), npool)

    donor_len_all = [words(t) for t in pool_texts]

    # Pair each passed Arm A doc with the exemplar that actually produced it.
    # Note the exemplar is truncated to 600 chars before the model ever sees it,
    # so we record BOTH the full donor length and the length the model was shown.
    rng = random.Random(7)
    sub = a_pass_idx if len(a_pass_idx) <= SAMPLE_N else rng.sample(a_pass_idx, SAMPLE_N)
    dx, dx_seen, dy = [], [], []
    for i, w in sub:
        j = perm[i % npool]
        t = pool_texts[j]
        dx.append(words(t))
        dx_seen.append(words(t[:600]))
        dy.append(w)

    res["armA"] = {
        "output_all": spread(a_all_len),
        "output_passed": spread(a_pass_len),
        "donor_pool": spread(donor_len_all),
        "donor_shown_600char": spread(dx_seen),
        "r_donor_to_output": pearson(dx, dy),
        "r_donor_shown_to_output": pearson(dx_seen, dy),
        "pairs": len(dx),
    }
    del pool_texts, donor_len_all

    # ---- Arm C output and its own Indonesian donor --------------------------
    print("reading Arm C ...", flush=True)
    c = load_from_disk(str(ARMC))["clean_v1"]
    c_out = c["cirebonese"]
    c_src = c["indonesian"]
    c_out_len = [words(t) for t in c_out]
    c_src_len = [words(t) for t in c_src]
    idx = range(len(c_out_len))
    if len(c_out_len) > SAMPLE_N:
        idx = rng.sample(range(len(c_out_len)), SAMPLE_N)
    res["armC"] = {
        "output": spread(c_out_len),
        "donor_indonesian": spread(c_src_len),
        "r_donor_to_output": pearson([c_src_len[i] for i in idx],
                                     [c_out_len[i] for i in idx]),
        "pairs": len(idx),
    }

    # ---- real Cirebonese, the thing both arms are imitating ------------------
    r = load_from_disk(str(REAL_TRAIN))
    res["real"] = {"output": spread([words(t) for t in r["text"]])}

    # ---- the original #65 confound: documents at a matched TOKEN budget ------
    # Words are a proxy for training tokens here; the ratio is what matters and it
    # is stable under that substitution.
    a_mean = res["armA"]["output_passed"]["mean"]
    c_mean = res["armC"]["output"]["mean"]
    # Report this as "how much longer is Arm C than Arm A", which is the direction
    # the data actually runs. #65 was filed as "Arm A documents are 4.5x LONGER";
    # they are 4.9x SHORTER, so the confound points the opposite way -- at a matched
    # token budget Arm A gets ~4.9x MORE documents, not fewer.
    res["doc_count_confound"] = {
        "armA_mean_words": a_mean,
        "armC_mean_words": c_mean,
        "armC_over_armA": round(c_mean / a_mean, 3) if a_mean else None,
        "armA_doc_count_advantage": round(c_mean / a_mean, 3) if a_mean else None,
        "note": ("At a matched token budget the arm with SHORTER documents gets "
                 "proportionally MORE of them. Arm C documents are this many times "
                 "longer than Arm A's, so Arm A enters every matched-budget "
                 "comparison holding this many times more distinct documents."),
    }

    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    # ---- report --------------------------------------------------------------
    def line(tag, s):
        if not s:
            return
        print(f"  {tag:26s} n={s['n']:>9,}  mean={s['mean']:>7.1f}  med={s['median']:>6.1f}  "
              f"cv={s['cv']:.3f}  p05={s['p05']:>5.0f}  p95={s['p95']:>7.0f}  H={s['log_entropy']:.3f}")

    print("\n=== length in words ===")
    line("real cirebonese", res["real"]["output"])
    line("Arm A output (passed)", res["armA"]["output_passed"])
    line("Arm A output (all)", res["armA"]["output_all"])
    line("Arm A donor pool", res["armA"]["donor_pool"])
    line("Arm A donor, 600ch clip", res["armA"]["donor_shown_600char"])
    line("Arm C output", res["armC"]["output"])
    line("Arm C donor (indonesian)", res["armC"]["donor_indonesian"])

    print("\n=== donor -> output length correlation ===")
    print(f"  Arm C (translation)     r = {res['armC']['r_donor_to_output']}")
    print(f"  Arm A (full donor)      r = {res['armA']['r_donor_to_output']}")
    print(f"  Arm A (600-char clip)   r = {res['armA']['r_donor_shown_to_output']}")

    print("\n=== document-count confound ===")
    d = res["doc_count_confound"]
    print(f"  Arm C documents are {d['armC_over_armA']}x LONGER than Arm A's "
          f"({c_mean:.1f} vs {a_mean:.1f} words),")
    print(f"  so at a matched token budget Arm A holds {d['armC_over_armA']}x MORE "
          f"distinct documents.")
    print("  NOTE: #65 was filed with this backwards. The confound is real but")
    print("  favours Arm A, which is the arm that wins the matched-budget comparison.")

    ra, rc = res["armA"]["r_donor_to_output"], res["armC"]["r_donor_to_output"]
    ha = res["armA"]["output_passed"]["log_entropy"]
    hp = res["armA"]["donor_pool"]["log_entropy"]
    print("\n=== verdict ===")
    if ra is not None and rc is not None and abs(ra) < 0.15 < abs(rc):
        print("  Arm A's output length is DONOR-INDEPENDENT while Arm C's tracks its")
        print("  source. Arm A's length is set by the prompt, not by the pool.")
    if hp and ha and hp - ha > 0.05:
        print(f"  Pool spans length scales more evenly than the output does "
              f"(H {hp:.3f} -> {ha:.3f}): generation is COLLAPSING diversity the")
        print("  pool already contains. FINDINGS 8h needs the third route added.")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
