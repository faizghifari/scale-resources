"""Cirebonese replication: does the Balinese story hold on the harder language?

Balinese has 13.5M real tokens. Cirebonese has 987,223 -- 13.7x less. If the
finding "repetition does not scale, synthetic data is what makes scale usable"
is real, this is where it should show most starkly.

EVALUATION. NusaX has no `cbn` and no public Cirebonese benchmark exists, so
`phase20_build_cbn_eval.py` built one: `dataset/eval/cbn_ood_clean`, 673 docs /
166,759 tokens with ZERO 10-gram overlap against training. Selected on
dissimilarity, so it RANKS checkpoints; absolute values are not comparable to
the Balinese numbers.

Points, in priority order (the user dropped the 300M cell to make room for an
Arm A Cirebonese corpus, which is generating concurrently):

    real_4x        real x4                      ~3.9M tokens
    real_16x       real x16                     ~15.8M tokens
    mixC_100M      real x4 + Arm C 100M         ~104M tokens
    mixA_100M      real x4 + Arm A 100M         ~104M tokens   (blocked on generation)

real_16x is the repetition-limit probe: on Balinese, x16 gave the best
in-distribution perplexity in the whole programme and the second-worst OOD.

Sizes: both 33.5M and 125.6M. 987K real tokens against 125.6M parameters is far
off Chinchilla, and the Balinese sweep put the mixture optimum at 125.6M for
359M tokens -- at ~104M tokens the smaller model may well win, and it trains 3x
faster, so the cell is cheap to have.
"""
import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))

from datasets import load_from_disk, concatenate_datasets  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

PY = str(ROOT / ".venv/bin/python")
TOKENIZER = str(ROOT / "models/tokenizers_v6/cbn_only_16k")
REAL_TRAIN = str(ROOT / "dataset/cpt/cbn_expanded_v4_train")
REAL_VAL = str(ROOT / "dataset/cpt/cbn_expanded_v4_val")
OOD_SET = ROOT / "dataset/eval/cbn_ood_clean"
ARMC = str(ROOT / "dataset/synthetic_gen_parallel_clean")
ARMC_SPLIT = "clean_v1"
ARMC_COL = "cirebonese"
ARM_A_JSONL = ROOT / "dataset/arms/a/cbn/raw/gen_scaled_cirebonese_A.jsonl"
# Real, human-written Javanese. Cirebonese IS a Javanese variety, so this is the
# closest real auxiliary data that exists -- and at ~40M tokens it is 40x the
# entire Cirebonese real corpus. Used here to ask the question synthetic data
# cannot answer on its own: is 40M tokens of a real NEIGHBOUR language worth more
# than 100M tokens of synthetic TARGET language?
JAV_TRAIN = str(ROOT / "dataset/cpt/jav_clean_v3")

DATA_ROOT = ROOT / "autoresearch/exp/cache/phase21_data"
MODEL_ROOT = ROOT / "autoresearch/exp/cache/phase21_models"
RESULTS = ROOT / "autoresearch/experiments/results/phase21_cirebonese.json"

SEQ_LEN = 512
LR = 6e-4
WARMUP_RATIO = 0.02
SEED = 42

# dim, layers, heads, ffn, params (params counted analytically against the
# 16,001-token cbn_only_16k vocab with tied embeddings, so tokens_per_param is
# comparable across the row).
#
# tiny and large exist to answer ONE question: Arm A beats Arm C by 43.2 ppl at
# 33.5M and by 13.3 ppl at 125.6M. Extrapolating that narrowing, the advantage
# reaches zero somewhere near 250-350M -- which would mean gap guidance is a
# scarcity aid that a big enough model does not need. Two points cannot
# distinguish a trend from a pair of noisy draws, so the curve gets extended in
# both directions on the SAME matched budget.
SIZES = {
    "tiny":  (256, 6, 4, 688, 8_839_000),
    "small": (512, 8, 8, 1376, 33_497_600),
    "gpt2":  (768, 12, 12, 3072, 125_600_000),
    "large": (1024, 16, 16, 4096, 284_800_000),
}

# name -> (synth_budget_tokens, synth_arm, real_repeats)
#
# A budget of None means "decided at runtime from the Arm A corpus": Arm A takes
# everything it has, and mixC_match is cut to that exact token count. This is the
# Balinese lesson -- Arm A cannot be sized in advance because the generator bills
# in ITS tokenizer and loses a further ~38% of Cirebonese output to language-ID
# rejection, so any fixed target silently unmatches the comparison.
POINTS = {
    "real_4x": (0, None, 4),
    "real_16x": (0, None, 16),
    "mixC_100M": (100_000_000, "C", 4),     # Arm C dose-response point
    "mixA_match": (None, "A", 4),           # all of Arm A
    "mixC_match": (None, "C", 4),           # Arm C cut to Arm A's exact budget
    # ARM C DOSE-RESPONSE LADDER (phase27). The matched-budget comparison caps
    # Arm C at Arm A's 88.9M tokens, but Arm C's corpus holds ~983.5M -- 11.1x
    # the cap -- because translation is not limited by an exemplar pool the way
    # gap guidance is. Capping it answers "which recipe is better per token" and
    # says nothing about "which recipe is better", which is the question that
    # decides what to actually build.
    #
    # There is already a hint that the two answers differ. At 125.6M a mere 9%
    # more Arm C tokens (mixC_100M, 101.5M) scored 232.87 against mixC_match's
    # 253.44 +- 8.20 over three seeds -- and against Arm A's 231.91 +- 3.48.
    # One extra tenth of a corpus appears to erase the whole Arm A advantage.
    # At 33.5M the same +9% did nothing (mixC_match_plus9pct 288.04 vs 287.20),
    # so the data hunger is SIZE-DEPENDENT, which is exactly what the phase24
    # tok/param column predicts and what these points are built to measure.
    #
    # Budgets are in TRAINING tokens and are pre-filter: prepare() walks the
    # corpus in shuffled order applying the same post-hoc filter Arm A gets, and
    # stops when the budget is met, so a budget above the filtered total simply
    # takes everything.
    # Diversity rungs: same tokens as mixA_match, spread over fewer distinct
    # documents. See ARM_A_DIVERSITY for why latents are the axis.
    "mixA_div05": (None, "A", 4),
    "mixA_div15": (None, "A", 4),
    "mixA_div40": (None, "A", 4),
    "mixC_200M": (200_000_000, "C", 4),     # ~1.6 tok/param at 125.6M
    "mixC_400M": (400_000_000, "C", 4),     # ~3.2 tok/param at 125.6M
    "mixC_full": (10_000_000_000, "C", 4),  # everything that survives the filter
    # DILUTION LADDER (phase 33). Every cell above holds real data at x4 while
    # synthetic grows, so the real FRACTION collapses as the budget rises:
    #
    #     mixC_match   93.1M total   real 3.73M   4.01%   in-dist  46.66
    #     mixC_400M   404.9M total   real 3.73M   0.92%   in-dist  78.51
    #     mixC_full   987.0M total   real 3.73M   0.38%   in-dist 128.79
    #
    # OOD improves 39% down that column while in-distribution real Cirebonese
    # perplexity worsens 176%. The ladder therefore varies synthetic volume and
    # DILUTES real data simultaneously, and cannot say which one moved in-dist.
    # That is the largest live threat to the headline result, so it gets tested
    # directly: hold synthetic at 404.9M and raise real repeats instead.
    #
    # r16 is the load-bearing cell -- 3.56% real, which restores the matched-budget
    # 4.01% at 4.3x the synthetic budget. If in-dist recovers toward 46 while OOD
    # stays near 177, dilution is the cause and the remedy is known.
    #
    # The real corpus is only 933,244 tokens, so the real fraction cannot be
    # restored without heavy REPETITION -- r16 is 16 epochs of 3,507 documents.
    # That is the trade this ladder actually measures, and it is why r40 is here:
    # if more real helps at r16 but hurts at r40, the repetition cost (§8h) has
    # overtaken the dilution benefit and the optimum is somewhere between.
    "mixC_400M_r16": (400_000_000, "C", 16),
    "mixC_400M_r40": (400_000_000, "C", 40),
    # REAL NEIGHBOUR LANGUAGE AT SCALE (phase 34 / #69). Real Javanese is the most
    # token-efficient data measured anywhere in this programme:
    #     mixJav      47.7M tokens -> OOD 218.22   (real Javanese, half the budget)
    #     mixA_match  91.2M tokens -> OOD 231.27
    #     mixC_match  93.1M tokens -> OOD 253.44
    # and the eval is not merely rewarding family resemblance: javOnly (Javanese
    # alone, every Cirebonese doc dropped) scores 487.26, far worse, so cbn_ood_clean
    # genuinely discriminates Cirebonese from the Javanese family.
    #
    # Nothing has ever combined Javanese WITH Arm C at volume. The 400M probe runs
    # first: if it does not beat mixC_400M's 177.25, the full-corpus cell is not
    # worth another 17h.
    #
    # Keep Javanese repeats at the same x4 as the real Cirebonese. Phase 33 showed
    # repeating scarce real data is actively harmful to OOD (r16 -> 353.60,
    # r40 -> 464.22 against r4's 177.25), and Javanese is real data too.
    "mixC_400M_jav": (400_000_000, "CJAV", 4),
    "mixC_full_jav": (10_000_000_000, "CJAV", 4),
    "mixJav": (0, "JAV", 4),                # real x4 + ~40M REAL Javanese
    # Validity check on the OOD eval itself, not a competitive recipe. mixJav is
    # 92% Javanese by tokens and beats the 100M synthetic mixture, which is only
    # interpretable if cbn_ood_clean actually discriminates Cirebonese from
    # Javanese. Training on Javanese ALONE (repeats=0 drops every Cirebonese
    # document) puts a number on that: score it near mixJav and the eval is
    # measuring the Javanese family rather than Cirebonese, which would caveat
    # every figure in section 8.
    "javOnly": (0, "JAV", 0),
}

# Written by prepare() when mixA_match is built, read when mixC_match is built,
# so the two cells match even across separate invocations of this script.
BUDGET_FILE = DATA_ROOT / "armA_budget_tokens.json"


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return {
        "exp": "phase21_cirebonese_mixing",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("Does the Balinese result -- repetition does not scale, "
                     "synthetic data makes scale usable -- replicate on Cirebonese, "
                     "which has 13.7x less real data?"),
        "eval": {
            "ood": str(OOD_SET),
            "caveat": ("built by zero-10-gram-overlap filtering, selected on "
                       "dissimilarity -> ranks checkpoints, absolute values not "
                       "comparable to the Balinese NusaX numbers"),
        },
        "real_tokens": 987_223,
        "points": {},
    }


def save(r):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=2, ensure_ascii=False))


def count_tokens(tok, data_dir, sample=4000):
    ds = load_from_disk(data_dir)
    n = len(ds)
    if n <= sample:
        total = sum(len(tok(t, add_special_tokens=False)["input_ids"])
                    for t in ds["text"])
        return total, True
    idx = sorted(random.Random(0).sample(range(n), sample))
    m = statistics.mean(len(tok(t, add_special_tokens=False)["input_ids"])
                        for t in ds.select(idx)["text"])
    return int(m * n), False


# name -> fraction of Arm A's DISTINCT passing documents to retain, by keeping
# only some gap latents. Holding the token budget fixed while shrinking the
# distinct set forces the remainder to repeat, which is the repeat-value decay
# curve for synthetic data -- the question of whether generation is worth
# scaling past the point where it starts re-covering ground.
#
# Latent, not exemplar, is the granularity available. gen_scaled_cirebonese_A
# records `i`, `arm`, `latent`, `text` and drops the `exemplar` string the pilot
# files kept, so exemplar identity is not recoverable from disk without
# replaying the pool permutation. Latents are the coarser axis but the more
# meaningful one: they are the SAE gap regions the whole method is built on, and
# all 182 are present (top-10 latents hold 14.3% of documents, median 1,077
# docs/latent, so restricting by latent shrinks the corpus smoothly).
ARM_A_DIVERSITY = {
    "mixA_div05": 0.05,
    "mixA_div15": 0.15,
    "mixA_div40": 0.40,
}


def load_arm_a(keep_fraction=None, seed=SEED):
    """Passing Arm A Cirebonese docs, re-adjudicated under the current filter.

    Records carry the verdict they got AT GENERATION TIME. The Cirebonese
    `min_lang_prob` was lowered 0.7 -> 0.5 partway through the run (see
    scripts/quality_utils.py for why), so records written before that point were
    judged by a stricter bar than records written after. Re-scoring the rejected
    jav-labelled ones here makes the corpus uniform without regenerating
    anything -- the text is all on disk.

    Sundanese was also admitted partway through (Cirebon is on the
    Javanese-Sundanese border), so sun-labelled rejects are re-checked too.
    Everything else -- bew, ban, mad, ind -- stays out at any threshold, so
    re-running LID on those would be wasted work.
    """
    texts, recovered = [], 0
    if not ARM_A_JSONL.exists():
        return texts
    sys.path.insert(0, str(ROOT / "autoresearch/exp"))
    from lid_utils import check_text
    from posthoc_filter import PosthocFilter
    pf = PosthocFilter()

    keep_latents = None
    if keep_fraction is not None:
        # First pass: count passing docs per latent, then take latents in a
        # SHUFFLED order until the target document fraction is covered. Shuffled
        # rather than largest-first, because taking the biggest latents would
        # confound "fewer latents" with "the most productive latents" and the
        # curve would measure latent quality instead of latent breadth.
        counts = {}
        with open(ARM_A_JSONL, encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("passed") and "text" in d:
                    counts[d.get("latent")] = counts.get(d.get("latent"), 0) + 1
        total = sum(counts.values())
        order = sorted(counts)
        random.Random(seed).shuffle(order)
        keep_latents, acc = set(), 0
        for lat in order:
            if acc >= keep_fraction * total:
                break
            keep_latents.add(lat)
            acc += counts[lat]
        print(f"  [arm A] diversity {keep_fraction:.0%}: keeping "
              f"{len(keep_latents)}/{len(counts)} latents, {acc:,}/{total:,} "
              f"({acc/total:.1%}) distinct docs", flush=True)

    with open(ARM_A_JSONL, encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if "text" not in d:
                continue
            if keep_latents is not None and d.get("latent") not in keep_latents:
                continue
            if d.get("passed"):
                cand = d["text"]
            elif str(d.get("lid_label", "")).startswith(("jav", "jv", "sun", "su")):
                ok, _reason, _label, _prob = check_text(d["text"], "cirebonese")
                if not ok:
                    continue
                cand = d["text"]
                recovered += 1
            else:
                continue
            # Post-hoc filter: drops plain Sundanese and invented word-forms,
            # neither of which the generation-time LID check can see. Applied to
            # Arm C identically so the matched-budget pair clears the same bar.
            if pf.ok(cand):
                texts.append(cand)
    if recovered:
        print(f"  [arm A] recovered {recovered:,} jav-labelled docs under the "
              f"0.5 threshold", flush=True)
    pf.report("arm A")
    return texts


def prepare(name, synth_budget, arm, repeats, tok):
    out_dir = DATA_ROOT / name
    if (out_dir / "state.json").exists():
        print(f"  [{name}] reusing", flush=True)
        return str(out_dir)

    real = load_from_disk(REAL_TRAIN)
    parts = [real] * repeats
    print(f"  [{name}] real {len(real):,} docs x{repeats}", flush=True)

    # "CJAV" = Arm C synthetic AND real Javanese together. Every cell so far uses
    # Javanese INSTEAD of synthetic (mixJav) or alone (javOnly), never WITH it at
    # volume -- which is the gap #69 exists to close, since mixJav reached OOD
    # 218.22 on 47.7M tokens against Arm A's 231.27 on 91.2M and Arm C's 253.44 on
    # 93.1M. Real neighbour-language text is the most token-efficient data measured.
    #
    # Implemented as a flag rather than a new branch so the Arm C selection path
    # below is byte-identical: CJAV runs exactly the mixC pipeline and appends
    # Javanese at the end. The existing "JAV" branch is untouched, so mixJav and
    # javOnly still reproduce.
    want_jav = (arm == "CJAV")
    if want_jav:
        arm = "C"

    if arm == "JAV":
        jav = load_from_disk(JAV_TRAIN)
        jav = jav.remove_columns([c for c in jav.column_names if c != "text"])
        print(f"  [{name}] Javanese {len(jav):,} real docs (all of it)", flush=True)
        combined = concatenate_datasets(parts + [jav]).shuffle(seed=SEED + 1)
        combined.save_to_disk(str(out_dir))
        return str(out_dir)

    # Resolve a None budget: Arm A defines it, Arm C inherits it.
    if synth_budget is None:
        if arm == "C":
            if not BUDGET_FILE.exists():
                raise SystemExit(
                    f"[{name}] mixC_match needs mixA_match's budget, but "
                    f"{BUDGET_FILE} does not exist -- build mixA_match first")
            synth_budget = json.loads(BUDGET_FILE.read_text())["tokens"]
            print(f"  [{name}] matching Arm A at {synth_budget:,} tokens", flush=True)
        else:
            synth_budget = -1   # Arm A: take everything, measured below

    if synth_budget > 0 and arm == "C":
        # Arm C gets the SAME post-hoc filter as Arm A. The matched-budget
        # comparison only means anything if both corpora clear the same quality
        # bar -- filtering one arm and not the other would hand the unfiltered
        # arm a free token advantage in exchange for worse text.
        #
        # Walked in shuffled order and stopped once the budget is met, rather
        # than filtering all 748M tokens to then discard most of it.
        from datasets import Dataset
        from posthoc_filter import PosthocFilter
        pf = PosthocFilter()
        ds = load_from_disk(ARMC)[ARMC_SPLIT]
        order = list(range(len(ds)))
        random.Random(SEED).shuffle(order)
        # EXACT token accounting, not a probe. A 1,500-doc probe estimated Arm C
        # at 580 tok/doc when the true mean is 637, which handed Arm C 9.8% more
        # synthetic tokens than the arm it is supposed to match -- the same
        # defect fixed on the Balinese pair, an order of magnitude larger here.
        # Arm A already counts exactly (it defines the budget), so Arm C must
        # too, or "matched" is decided by probe error.
        # MEMORY. This used to accumulate the kept TEXT in a Python list and hand
        # it to Dataset.from_dict. That is fine at the matched budget (~93M
        # tokens) but mixC_full is 10.6x larger, and the list plus the Arrow copy
        # plus the shuffle materialisation peaked at ~22.4GB on a 23GB box and was
        # OOM-killed (rc=137, 2026-08-21) after ~15 minutes of prep. Accumulating
        # INDICES instead and materialising with ds.select() keeps the corpus
        # memory-mapped end to end, so peak RSS no longer scales with the budget.
        #
        # The decision sequence is unchanged -- same shuffled walk, same filter,
        # same exact token accounting, same stopping rule -- so every cell already
        # trained reproduces byte-for-byte. Only what gets STORED changed.
        kept_idx, kept_n, tot = [], 0, 0
        for s in range(0, len(order), 20000):
            idxs = sorted(order[s:s + 20000])
            chunk = ds.select(idxs)
            pairs = [(i, t) for i, t in zip(idxs, chunk[ARMC_COL])
                     if t and pf.ok(t)]
            if not pairs:
                continue
            texts = [t for _, t in pairs]
            lens = [len(x) for x in
                    tok(texts, add_special_tokens=False)["input_ids"]]
            for (i, _t), ln in zip(pairs, lens):
                if tot + ln > synth_budget:
                    break
                kept_idx.append(i)
                kept_n += 1
                tot += ln
            if tot >= synth_budget or kept_n < len(texts):
                break
        if not kept_idx:
            raise SystemExit(
                f"[{name}] Arm C: nothing survived the post-hoc filter")
        print(f"  [{name}] Arm C {tot/kept_n:.0f} tok/doc -> {kept_n:,} "
              f"docs, {tot:,} tokens exact (target {synth_budget:,}, "
              f"{tot/synth_budget - 1:+.2%})", flush=True)
        pf.report("arm C")
        sel = ds.select(kept_idx)
        sel = sel.remove_columns([c for c in sel.column_names if c != ARMC_COL])
        parts.append(sel.rename_column(ARMC_COL, "text"))

    elif synth_budget != 0 and arm == "A":
        from datasets import Dataset
        frac = ARM_A_DIVERSITY.get(name)
        texts = load_arm_a(keep_fraction=frac)
        if not texts:
            raise SystemExit(f"[{name}] Arm A corpus is empty -- generation not done")
        # Exact count, streamed: this decides the budget for BOTH arms, so no
        # probe estimate. Chunked because tok(list_of_all) is what OOM-killed
        # phase03c.
        tot = 0
        for i in range(0, len(texts), 20000):
            tot += sum(len(x) for x in
                       tok(texts[i:i + 20000], add_special_tokens=False)["input_ids"])
        per_doc = tot / len(texts)
        if frac is not None:
            # DIVERSITY RUNG. The token budget is held at mixA_match's exact
            # figure and the restricted corpus is TILED to reach it, so the only
            # thing that changes across the ladder is how many distinct
            # documents those tokens are spread over. Without the tiling this
            # would be a token-budget experiment wearing a diversity label.
            if not BUDGET_FILE.exists():
                raise SystemExit(
                    f"[{name}] diversity rungs match mixA_match's budget, but "
                    f"{BUDGET_FILE} does not exist -- build mixA_match first")
            target = json.loads(BUDGET_FILE.read_text())["tokens"]
            rng = random.Random(SEED)
            rng.shuffle(texts)
            need = int(round(target / per_doc))
            reps = need / len(texts)
            tiled = (texts * (int(need // len(texts)) + 1))[:need]
            print(f"  [{name}] Arm A diversity {frac:.0%}: {len(texts):,} "
                  f"distinct docs tiled {reps:.2f}x -> {len(tiled):,} docs "
                  f"({int(need * per_doc):,} tokens, target {target:,})",
                  flush=True)
            texts, tot = tiled, int(need * per_doc)
        elif synth_budget > 0 and tot > synth_budget:
            keep = int(synth_budget / per_doc)
            rng = random.Random(SEED)
            rng.shuffle(texts)
            texts = texts[:keep]
            tot = int(keep * per_doc)
        if frac is None:
            print(f"  [{name}] Arm A {per_doc:.0f} tok/doc -> {len(texts):,} "
                  f"docs ({tot:,} tokens)", flush=True)
            # Only the unrestricted cell defines the shared budget. A diversity
            # rung writing here would silently re-baseline every later mixC cell.
            BUDGET_FILE.parent.mkdir(parents=True, exist_ok=True)
            BUDGET_FILE.write_text(json.dumps(
                {"tokens": tot, "docs": len(texts),
                 "tok_per_doc": round(per_doc, 1)}, indent=2))
        parts.append(Dataset.from_dict({"text": texts}))

    if want_jav:
        jav = load_from_disk(JAV_TRAIN)
        jav = jav.remove_columns([c for c in jav.column_names if c != "text"])
        print(f"  [{name}] + Javanese {len(jav):,} real docs (all of it)", flush=True)
        parts.append(jav)

    combined = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
    combined = combined.shuffle(seed=SEED + 1)
    combined.save_to_disk(str(out_dir))
    return str(out_dir)


def train_one(name, data_dir, out_dir, dim, layers, heads, ffn, seed=SEED):
    # Effective batch is held at 32x512 tokens for every size, so the optimiser
    # sees the same number of updates per token across the sweep.
    #
    # 1024-dim measured on this card at seq 512 before committing the run:
    #   bs 8  + checkpointing   5.07 GiB   7,304 tok/s
    #   bs 8  no checkpointing  8.70 GiB   8,945 tok/s   <- chosen
    #   bs 16 no checkpointing 13.66 GiB   9,316 tok/s   (4% faster, no headroom)
    per_dev, accum = (16, 2) if dim <= 512 else (8, 4)
    ckpt = ["--gradient_checkpointing"] if dim == 768 else ["--no_gradient_checkpointing"]
    # CRASH SURVIVAL. This used to be --save_strategy epoch with
    # --num_train_epochs 1.0, which means the first and ONLY checkpoint is written
    # after the last step. That is fine for the 93.1M-token cells (~2h) and a bad
    # bet for mixC_full: 987M tokens is 60,379 steps, measured at 1.05 it/s on this
    # card once past warmup -- ~16h -- and dmesg shows this box being OOM-killed
    # roughly weekly (Aug 15, Aug 17, Aug 21, 2026). An unprotected 16h run here
    # loses everything to one kill.
    #
    # Saving every 2,000 steps is a checkpoint roughly every 45 minutes, keeping
    # one, at ~2GB and a few seconds per write -- under 1% overhead. trainer
    # .save_model() still writes the final model to output_dir root regardless of
    # strategy, so the artifact every downstream scorer reads is unchanged.
    #
    # --resume_from_checkpoint is store_true and no-ops with "starting fresh" when
    # output_dir holds no checkpoint, so it is safe on first run as well as retry.
    #
    # REPRODUCIBILITY: a run that completes without interruption is unaffected --
    # this changes file writes only, not seeds, data order, or optimiser state. A
    # run that actually RESUMES is not guaranteed bit-identical to an uninterrupted
    # one, because HF restores RNG state but replays the dataloader by skipping
    # batches. That trade is worth taking when the alternative is losing the run.
    cmd = [PY, "train.py",
           "--tokenizer_path_or_id", TOKENIZER,
           "--train_dirs", data_dir, "--val_dirs", REAL_VAL,
           "--output_dir", str(out_dir), "--seq_len", str(SEQ_LEN),
           "--seed", str(seed), "--num_train_epochs", "1.0",
           "--per_device_train_batch_size", str(per_dev),
           "--gradient_accumulation_steps", str(accum),
           "--per_device_eval_batch_size", "8",
           "--learning_rate", str(LR), "--warmup_ratio", str(WARMUP_RATIO),
           "--dim", str(dim), "--n_layers", str(layers),
           "--n_heads", str(heads), "--intermediate_size", str(ffn),
           "--save_strategy", "steps", "--save_steps", "2000",
           "--save_total_limit", "1", "--resume_from_checkpoint",
           "--no_load_best_model_at_end",
           "--eval_strategy", "epoch", "--report_to", "none",
           "--compact_blocks"] + ckpt
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    log = MODEL_ROOT / f"{name}.trainlog"
    t0 = time.time()
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    return rc, time.time() - t0, str(log)


def score(model_dir, dataset_dir, tok):
    """Token-weighted perplexity, same estimator as phase10 so the Cirebonese
    numbers are internally comparable even though they are not comparable to
    the Balinese ones."""
    import torch
    from transformers import AutoModelForCausalLM
    ds = load_from_disk(str(dataset_dir))
    model = AutoModelForCausalLM.from_pretrained(str(model_dir)).cuda().eval()
    tot_nll, tot_tok = 0.0, 0
    with torch.no_grad():
        for t in ds["text"]:
            ids = tok(t, add_special_tokens=False, truncation=True,
                      max_length=SEQ_LEN)["input_ids"]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids]).cuda()
            out = model(x, labels=x)
            n = len(ids) - 1
            tot_nll += out.loss.item() * n
            tot_tok += n
    del model
    torch.cuda.empty_cache()
    return (math.exp(tot_nll / tot_tok) if tot_tok else float("nan")), tot_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None,
                    help="comma list of size/point, e.g. gpt2/real_4x,small/mixC_100M")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="training seed. Every cell in the table is n=1 at seed "
                         "42, so the Arm A vs Arm C gaps (43.2 ppl at 33.5M, "
                         "13.3 at 125.6M) have no error bar. Re-running a cell "
                         "at another seed writes it as <cell>__sN, leaving the "
                         "seed-42 result untouched. NOTE this varies the "
                         "optimiser only -- prepare() caches one dataset per "
                         "point, so the data selection is held fixed and the "
                         "spread measures training noise, not sampling noise.")
    args = ap.parse_args()

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    res = load_results()

    todo = []
    if args.only:
        for spec in args.only.split(","):
            size, point = spec.split("/")
            todo.append((size, point))
    else:
        for size in SIZES:
            for point in POINTS:
                todo.append((size, point))

    for size, point in todo:
        suffix = "" if args.seed == SEED else f"__s{args.seed}"
        name = f"{size}__{point}{suffix}"
        if name in res["points"] and "HEADLINE_ood" in res["points"][name]:
            print(f"[{name}] done, skipping", flush=True)
            continue
        budget, arm, repeats = POINTS[point]
        dim, layers, heads, ffn, params = SIZES[size]
        print(f"=== {name}  ({params/1e6:.1f}M params) ===", flush=True)

        data_dir = prepare(point, budget, arm, repeats, tok)
        ntok, exact = count_tokens(tok, data_dir)
        print(f"  {ntok:,} training tokens ({ntok/params:.2f} tok/param)", flush=True)

        out_dir = MODEL_ROOT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        rc, secs, log = train_one(name, data_dir, out_dir, dim, layers, heads,
                                  ffn, seed=args.seed)
        if rc != 0:
            print(f"  FAILED rc={rc}; {log}", flush=True)
            res["points"][name] = {"failed": True, "log": log}
            save(res)
            continue

        ood, ood_tok = score(out_dir, OOD_SET, tok)
        ind, ind_tok = score(out_dir, REAL_VAL, tok)
        res["points"][name] = {
            "size": size, "point": point, "params": params, "seed": args.seed,
            "tokens": ntok, "tokens_exact": exact,
            "tokens_per_param": round(ntok / params, 3),
            "train_seconds": round(secs, 1),
            "HEADLINE_ood": {"ood_ppl": round(ood, 2), "ood_tokens": ood_tok},
            "in_distribution": {"ppl": round(ind, 2), "tokens": ind_tok},
        }
        save(res)
        print(f"  OOD {ood:.2f}   in-dist {ind:.2f}   ({secs/60:.1f} min)", flush=True)

    print("\nPHASE21 SUMMARY", flush=True)
    print(f"{'point':22s} {'params':>8s} {'tokens':>12s} {'OOD':>9s} {'in-dist':>9s}", flush=True)
    for k, v in res["points"].items():
        if v.get("failed"):
            continue
        print(f"{k:22s} {v['params']/1e6:7.1f}M {v['tokens']:12,} "
              f"{v['HEADLINE_ood']['ood_ppl']:9.2f} {v['in_distribution']['ppl']:9.2f}",
              flush=True)
    print("PHASE21 COMPLETE", flush=True)

    # EXIT NONZERO IF ANY REQUESTED CELL FAILED. This used to print "FAILED rc=N"
    # for the cell, record {"failed": True}, continue, and then exit 0 -- so every
    # caller that gated on this script's return code was gated on nothing. It bit
    # chain_phase31 exactly once: gpt2/mixC_full died on a TrainingArguments
    # ValueError, phase21 returned 0, the chain's "abort if rc != 0" guard passed,
    # and the scaling fit re-published a verdict built on four unchanged points.
    #
    # Only cells asked for in THIS invocation count. Stale failures recorded in
    # the results file by earlier runs must not fail an unrelated one.
    failed = [f"{size}__{point}" + ("" if args.seed == SEED else f"__s{args.seed}")
              for size, point in todo]
    failed = [n for n in failed if res["points"].get(n, {}).get("failed")]
    if failed:
        print(f"PHASE21 FAILED CELLS: {', '.join(failed)}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
