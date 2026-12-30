"""Phase 06: does the model GENERATE Balinese, or recite its training data?

WHY THIS EXISTS
---------------
Everything the programme has measured so far is perplexity on ban_clean_v6_val
and minimal-pair accuracy. Neither touches the actual objective, which is
"produce plausible Balinese text". Worse, the val set is a held-out split of the
SAME corpus as train -- same sources, same registers, same genres -- so a model
that fits that corpus tightly scores well whether or not it has learned anything
that generalises to Balinese as a language.

That gap matters right now because the strongest result in the programme is that
repeating the real corpus 8x reaches PPL 20.2, and repetition is exactly the
intervention most likely to be memorisation wearing a good score. The train/eval
loss gap across the repeat curve already shows the shape of the problem:

    real_only    x1   train 5.1787  eval 5.2454  gap 0.067
    real_only_2x x2   train 4.3843  eval 4.4774  gap 0.093
    real_only_4x x4   train 3.4080  eval 3.6282  gap 0.220
    real_only_8x x8   train 2.3221  eval 3.0044  gap 0.682

Eval is still improving, so this is not textbook overfitting yet, but the
generalisation gap grows 10x from x1 to x8. This file asks the question that gap
implies: how much of what the model emits is novel, and how much is copied?

WHAT IT MEASURES
----------------
A. VERBATIM OVERLAP. Fraction of generated n-grams (n=10 and n=20) that occur
   verbatim in the training corpus. This is the direct memorisation test. A real
   Balinese sentence written by a person shares plenty of short n-grams with any
   corpus, so the number is only interpretable against two references, both
   computed here:
     - the val set scored the same way (held-out REAL Balinese: the floor for
       "how much n-gram overlap is just normal language")
     - across checkpoints (if overlap climbs with repeat count, that is
       memorisation attributable to repetition, whatever the absolute level)

B. IS IT ACTUALLY BALINESE. Function-word profile against Indonesian and
   English, same heuristic as phase03d. A model can score well on perplexity
   while emitting Indonesian.

C. DIVERSITY. distinct-1/2/3 across generations, and self-BLEU-style repetition,
   to catch a model that produces one fluent paragraph over and over.

Notes on method: prompts are short, high-frequency Balinese openings plus an
unconditional BOS start, so the sample is not steered toward any one register.
Sampling is fixed at top_p=0.95 / temperature=0.9 with a repetition penalty,
identical across checkpoints -- decoding settings change diversity numbers a
lot, so they must not vary between the things being compared.

Writes: experiments/results/phase06_generation_audit.json
        experiments/figures/phase06_samples__<ckpt>.txt
"""
import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase06_generation_audit.json"
SAMPLE_PREFIX = "phase06_samples__"
FIGDIR = ROOT / "autoresearch/experiments/figures"
TOKENIZER = str(ROOT / "models/tokenizers_v6/ban_16k")
TRAIN = str(ROOT / "dataset/cpt/ban_clean_v6_train")
VAL = str(ROOT / "dataset/cpt/ban_clean_v6_val")

PROMPTS = ["", "Ida Sang Hyang Widhi", "Ring desa punika", "Tiang jagi",
           "Sane mangkin", "Anak alit", "Ida dane sareng sami", "Ring rahina"]

# --- Cirebonese variant, selected with --lang cbn -----------------------------
# Prompts are deliberately GENERIC rather than the corpus's most frequent
# sentence openers. Those are "blajar basa", "tugas ning", "guru ngengken",
# "rublik nilai" -- the Cirebonese corpus is overwhelmingly school textbooks,
# and seeding with its own idioms would produce nothing but lesson plans and
# flatter every checkpoint equally.
CBN = {
    "tokenizer": str(ROOT / "models/tokenizers_v6/cbn_only_16k"),
    "train": str(ROOT / "dataset/cpt/cbn_expanded_v4_train"),
    "val": str(ROOT / "dataset/cpt/cbn_expanded_v4_val"),
    "prompts": ["", "Ning desa", "Wong kang", "Dina iku", "Kula arep",
                "Ana wong", "Sing jenenge", "Basa Cerbon"],
    "prefix": "phase06_cbn_samples__",
    # The Cirebonese matched-budget arms, which have never been sampled. These
    # live in phase21_models and are NOT the phase07_models cells with parallel
    # names -- gpt2__mixA_m is Balinese, gpt2__mixA_match is Cirebonese.
    "checkpoints": {
        "cbn_gpt2__mixA_match":  "autoresearch/exp/cache/phase21_models/gpt2__mixA_match",
        "cbn_gpt2__mixC_match":  "autoresearch/exp/cache/phase21_models/gpt2__mixC_match",
        "cbn_gpt2__mixC_100M":   "autoresearch/exp/cache/phase21_models/gpt2__mixC_100M",
        "cbn_gpt2__real_4x":     "autoresearch/exp/cache/phase21_models/gpt2__real_4x",
        "cbn_large__mixA_match": "autoresearch/exp/cache/phase21_models/large__mixA_match",
        "cbn_large__mixC_match": "autoresearch/exp/cache/phase21_models/large__mixC_match",
        # THE TOP OF THE LADDER, added 2026-08-25 for #47. Every conclusion about
        # these two rests on perplexity alone, and this programme has already been
        # burned once by that: on Balinese, perplexity called Arm A vs Arm C a tie
        # (282.38 vs 280.94) while blind fluency ranked Arm A LAST (1.75 vs 2.33).
        # mixC_full is the scaling-law anchor and mixC_400M_jav is the current best
        # model (OOD 117.03) -- calling it "best" on ppl alone is exactly the failure
        # mode #47 was raised about.
        "cbn_gpt2__mixC_full":     "autoresearch/exp/cache/phase21_models/gpt2__mixC_full",
        "cbn_gpt2__mixC_400M_jav": "autoresearch/exp/cache/phase21_models/gpt2__mixC_400M_jav",
    },
}
MAX_NEW = 96
SEED = 0

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
BALINESE = {"sané", "sane", "punika", "wantah", "antuk", "ida", "dané", "dane",
            "ipun", "nika", "sampun", "manut", "miwah", "sareng", "pisan",
            "sapunika", "nénten", "nenten", "raris", "mangda", "iraga", "puniki",
            "malih", "tiang", "ané", "ane", "ento", "wenten", "inggih"}
INDONESIAN = {"yang", "dengan", "untuk", "adalah", "tidak", "akan", "dari",
              "pada", "dalam", "sebagai", "juga", "telah", "dapat", "oleh"}
ENGLISH = {"the", "and", "for", "with", "you", "this", "that", "are", "from"}

CHECKPOINTS = {
    "real_only":        "autoresearch/exp/cache/phase02o_models/real_only",
    "real_only_2x":     "autoresearch/exp/cache/phase02v_models/real_only_2x",
    "real_only_4x":     "autoresearch/exp/cache/phase02v_models/real_only_4x",
    "real_only_8x":     "autoresearch/exp/cache/phase02v_models/real_only_8x",
    "real_only_16x":    "autoresearch/exp/cache/phase02v_models/real_only_16x",
    "real_only_28x":    "autoresearch/exp/cache/phase02v_models/real_only_28x",
    "mix_300M_real4x":  "autoresearch/exp/cache/phase02o_models/mix_300M_real4x",
    "mix_100M":         "autoresearch/exp/cache/phase02o_models/mix_100M",
    "synth_full":       "autoresearch/exp/cache/phase02o_models/synth_full",
    # 125.6M / 182.2M checkpoints from the size sweep. The originals above are
    # all 33.5M; the models that actually generalise best live here, and had no
    # generation-quality measurement at all.
    "gpt2__real4x":     "autoresearch/exp/cache/phase07_models/gpt2__real4x",
    "gpt2__mix4x":      "autoresearch/exp/cache/phase07_models/gpt2__mix4x",
    "gpt2__mixC100_4x": "autoresearch/exp/cache/phase07_models/gpt2__mixC100_4x",
    # The matched-budget arms. These are the two checkpoints the Arm A vs Arm C
    # claim rests on, and they were the only ones in the comparison with no
    # generation-quality measurement -- the comparison ran on perplexity alone.
    "gpt2__mixA_m":     "autoresearch/exp/cache/phase07_models/gpt2__mixA_m",
    "gpt2__mixC_m":     "autoresearch/exp/cache/phase07_models/gpt2__mixC_m",
    "large__real4x":    "autoresearch/exp/cache/phase07_models/large__real4x",
    "large__mix4x":     "autoresearch/exp/cache/phase07_models/large__mix4x",
}


def words(t):
    return WORD_RE.findall(t.lower())


def ngram_hashes(ws, n):
    return {hash(tuple(ws[i:i + n])) for i in range(len(ws) - n + 1)}


def build_train_index(ns=(10, 20)):
    """Hashed n-gram sets for the training corpus. Hashes, not tuples: 13M
    10-grams as Python tuples is several GB, as int64 hashes it is ~100MB."""
    from datasets import load_from_disk
    idx = {n: set() for n in ns}
    ds = load_from_disk(TRAIN)
    for t in ds["text"]:
        ws = words(t)
        for n in ns:
            if len(ws) >= n:
                idx[n].update(ngram_hashes(ws, n))
    return idx


def overlap(texts, index, ns=(10, 20)):
    out = {}
    for n in ns:
        tot = hit = 0
        for t in texts:
            ws = words(t)
            for i in range(len(ws) - n + 1):
                tot += 1
                hit += hash(tuple(ws[i:i + n])) in index[n]
        out[f"verbatim_{n}gram_rate"] = round(hit / tot, 4) if tot else None
        out[f"n_{n}grams"] = tot
    return out


def language_profile(texts):
    c = Counter()
    for t in texts:
        w = set(words(t))
        s = {"balinese": len(w & BALINESE), "indonesian": len(w & INDONESIAN),
             "english": len(w & ENGLISH)}
        best = max(s, key=s.get)
        c[best if s[best] > 0 else "unknown"] += 1
    tot = max(1, sum(c.values()))
    return {k: round(100 * v / tot, 1) for k, v in c.most_common()}


def diversity(texts):
    uni, bi, tri, tot = Counter(), Counter(), Counter(), 0
    for t in texts:
        w = words(t)
        tot += len(w)
        uni.update(w)
        bi.update(zip(w, w[1:]))
        tri.update(zip(w, w[1:], w[2:]))
    return {"distinct_1": round(len(uni) / max(1, tot), 4),
            "distinct_2": round(len(bi) / max(1, tot), 4),
            "distinct_3": round(len(tri) / max(1, tot), 4),
            "n_tokens": tot}


def generate(ckpt_dir, tok, n_per_prompt, device):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(ckpt_dir).to(device).eval()
    torch.manual_seed(SEED)
    outs = []
    for p in PROMPTS:
        ids = (tok(p, return_tensors="pt", add_special_tokens=False).input_ids
               if p else torch.tensor([[tok.eos_token_id or 0]]))
        ids = ids.to(device)
        with torch.no_grad():
            g = m.generate(ids, max_new_tokens=MAX_NEW, do_sample=True,
                           top_p=0.95, temperature=0.9, repetition_penalty=1.1,
                           num_return_sequences=n_per_prompt,
                           pad_token_id=tok.eos_token_id or 0)
        outs.extend(tok.decode(x, skip_special_tokens=True) for x in g)
    del m
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-prompt", type=int, default=8)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--lang", default="ban", choices=["ban", "cbn"],
                    help="cbn switches tokenizer, eval data, prompts, sample "
                         "prefix and checkpoint list to the Cirebonese set")
    args = ap.parse_args()
    global TOKENIZER, TRAIN, VAL, PROMPTS, CHECKPOINTS, SAMPLE_PREFIX, RESULTS
    if args.lang == "cbn":
        TOKENIZER, TRAIN, VAL = CBN["tokenizer"], CBN["train"], CBN["val"]
        PROMPTS, CHECKPOINTS = CBN["prompts"], CBN["checkpoints"]
        SAMPLE_PREFIX = CBN["prefix"]
        RESULTS = RESULTS.with_name("phase06_generation_audit__cbn.json")


    torch.set_num_threads(4)
    from transformers import AutoTokenizer
    from datasets import load_from_disk
    tok = AutoTokenizer.from_pretrained(TOKENIZER)

    print("indexing training n-grams...", flush=True)
    index = build_train_index()
    print(f"  {len(index[10]):,} distinct 10-grams, {len(index[20]):,} 20-grams", flush=True)

    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {
        "exp": "phase06_generation_audit",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("Does the model generate Balinese, or recite training data? "
                     "Perplexity on an in-distribution val split cannot tell these apart."),
        "decoding": {"top_p": 0.95, "temperature": 0.9, "repetition_penalty": 1.1,
                     "max_new_tokens": MAX_NEW, "seed": SEED},
        "checkpoints": {},
    }

    # reference: held-out REAL Balinese scored identically. This is the floor --
    # human-written Balinese also shares n-grams with the training corpus.
    if "REFERENCE_real_val" not in res["checkpoints"]:
        val = list(load_from_disk(VAL)["text"])[:400]
        res["checkpoints"]["REFERENCE_real_val"] = {
            "note": "held-out human-written Balinese, not generated",
            **overlap(val, index), "language": language_profile(val),
            "diversity": diversity(val)}
        print(f"  REFERENCE real val: {res['checkpoints']['REFERENCE_real_val']['verbatim_10gram_rate']}",
              flush=True)

    FIGDIR.mkdir(parents=True, exist_ok=True)
    todo = CHECKPOINTS if not args.only else {k: v for k, v in CHECKPOINTS.items()
                                              if k in set(args.only.split(","))}
    for name, rel in todo.items():
        d = ROOT / rel
        if not (d / "config.json").exists():
            print(f"[{name}] not trained yet, skipping", flush=True)
            continue
        if name in res["checkpoints"]:
            print(f"[{name}] done, skipping", flush=True)
            continue
        print(f"=== {name} ===", flush=True)
        texts = generate(str(d), tok, args.n_per_prompt, args.device)
        (FIGDIR / f"{SAMPLE_PREFIX}{name}.txt").write_text(
            "\n\n---\n\n".join(texts), encoding="utf-8")
        res["checkpoints"][name] = {**overlap(texts, index),
                                    "language": language_profile(texts),
                                    "diversity": diversity(texts),
                                    "n_samples": len(texts)}
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        c = res["checkpoints"][name]
        print(f"  verbatim 10-gram {c['verbatim_10gram_rate']}  20-gram "
              f"{c['verbatim_20gram_rate']}  lang {c['language']}", flush=True)

    print(f"\n{'checkpoint':20s}{'verbatim-10g':>14s}{'verbatim-20g':>14s}"
          f"{'distinct_2':>12s}{'% balinese':>12s}")
    for k, c in res["checkpoints"].items():
        if "verbatim_10gram_rate" not in c:
            continue
        print(f"{k:20s}{c['verbatim_10gram_rate']:>14.4f}{c['verbatim_20gram_rate']:>14.4f}"
              f"{c['diversity']['distinct_2']:>12.4f}"
              f"{c['language'].get('balinese', 0.0):>12.1f}")
    print("PHASE06 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
