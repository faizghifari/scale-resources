"""Phase 02v: consolidate the phase02o mixing result.

WHY THIS EXISTS
---------------
phase02o produced the strongest result in the programme:

    real_only          13.0M real x1                    real PPL 189.6
    mix_100M           13.0M real x1 + 100M synth       real PPL  86.4
    mix_300M           13.0M real x1 + 300M synth       real PPL 111.4
    mix_300M_real4x    13.0M real x4 + 300M synth       real PPL  40.0   <-- best

40.0 is 4.7x better than real-only and 2.2x better than the best x1 mix. It is
also a SINGLE RUN AT ONE SEED, and mix_300M_real4x differs from mix_300M in
three ways at once:

    (a) the real data is seen 4 epochs instead of 1
    (b) real is 15.7% of the mixture instead of 4.5%
    (c) the run is longer: 359M tokens instead of 312M

Nothing in phase02o separates those. This file does, with three families.

FAMILY 1 -- REAL-REPEAT-ONLY (the run that could invalidate the headline)
    real_only_2x / real_only_4x / real_only_8x, no synthetic at all.
    If real x4 alone already lands near 40, then synthetic data contributes
    almost nothing and the whole mixing story collapses into "repeat your real
    data", which is Muennighoff et al. (2023) and not news. This is the
    cheapest run in the file (~52M tokens) and the most dangerous to the
    programme's conclusion, so it goes first.

FAMILY 2 -- CONTROLS at fixed 300M synthetic
    mix_matched_tok    real x1 + ~346M synth, so TOTAL tokens match
                       mix_300M_real4x's 359M. Isolates confound (c): if this
                       comes back near mix_300M's 111 rather than near 40, run
                       length is not what did it.
    mix_300M_real2x    fills in the repeat curve between the two known points
    mix_300M_real8x    tests whether the gain keeps going past 4 epochs, which
    mix_300M_real16x   is exactly where Muennighoff predicts it should stop

FAMILY 3 -- SEED REPLICATES
    2 extra seeds each on real_only, mix_100M, mix_300M_real4x. Every phase02o
    point is n=1; without this the 40.0 vs 86.4 vs 189.6 ordering has no
    variance estimate attached and cannot be written up honestly.

Everything is held identical to phase02o: same 33.5M-parameter model trained
FROM SCRATCH, same seq_len/LR/schedule, same clean v6 eval, same minimal-pair
scoring. Data preparation is phase02o's own prepare(), imported rather than
reimplemented, and it writes into phase02o's data cache -- so the seed
replicates train on the byte-identical dataset directory the original run used.

Seed varies the model init and the data order, not the data itself.

Writes: experiments/results/phase02v_mixing_consolidation.json (incremental)
"""
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))

import phase02o_mixing_curve as base  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

RESULTS = ROOT / "autoresearch/experiments/results/phase02v_mixing_consolidation.json"
MODEL_ROOT = ROOT / "autoresearch/exp/cache/phase02v_models"

# mix_300M_real4x measured 358,961,808 training tokens. Matching that with real
# seen once needs 358,961,808 - 13,040,330 = 345,921,478 synthetic tokens.
MATCHED_SYNTH_BUDGET = 345_921_478

# (run_name, data_config_name, synth_budget, include_real, real_repeats, seed)
# data_config_name is the phase02o cache directory; runs that share one train on
# identical bytes. Ordered by information value per GPU-hour, not by family.
#
# REORDERED 2026-08-16 after real_only_4x came back at 37.70, BEATING the
# 359M-token mix_300M_real4x (40.02) with no synthetic data and 7x less compute.
# That makes the pure-repeat curve, not the mixture curve, the thing that needs
# nailing down, so it moves to the front. The original ordering assumed the
# mixture was the result and the repeat-only runs were a control.
#
# Two questions now, and they are different:
#   FIXED DATA    you have 13.0M real tokens. Repeat x4 -> 37.70; add 302M
#                 synthetic -> 40.02. Does synthetic earn its place at all?
#   FIXED COMPUTE you have ~359M tokens of budget. Spend it on 28 epochs of real
#                 (real_only_28x) or on real x4 + synthetic (mix_300M_real4x)?
#                 Muennighoff et al. say returns die after ~4 epochs, so this is
#                 where synthetic could still win -- and real_only_28x is the run
#                 that decides it.
RUNS = [
    # --- variance on the NEW headline, first because everything now rests on it ---
    ("real_only_4x__s123",      "real_only_4x",     0,    True, 4,  123),
    ("real_only_4x__s7",        "real_only_4x",     0,    True, 4,  7),
    # --- the pure-repeat curve: where do repeat returns actually stop? ---
    ("real_only_2x",            "real_only_2x",     0,    True, 2,  42),
    ("real_only_8x",            "real_only_8x",     0,    True, 8,  42),
    ("real_only_16x",           "real_only_16x",    0,    True, 16, 42),
    # --- compute-matched to mix_300M_real4x's 359M tokens: 13.04M x 28 = 365M ---
    ("real_only_28x",           "real_only_28x",    0,    True, 28, 42),
    # --- variance on the two cheapest reference points ---
    ("real_only__s123",         "real_only",        0,    True, 1,  123),
    ("real_only__s7",           "real_only",        0,    True, 1,  7),
    # --- variance on the OLD headline ---
    ("mix_300M_real4x__s123",   "mix_300M_real4x",  300_000_000, True, 4, 123),
    ("mix_300M_real4x__s7",     "mix_300M_real4x",  300_000_000, True, 4, 7),
    # --- the total-token control ---
    ("mix_matched_tok",         "mix_matched_tok",  MATCHED_SYNTH_BUDGET, True, 1, 42),
    #
    # CUT 2026-08-16, ~7h of GPU reclaimed for the model-size sweep (phase07).
    # These five mapped the IN-MIXTURE repeat curve and added seeds to mix_100M:
    #     mix_300M_real2x, mix_300M_real8x, mix_300M_real16x,
    #     mix_100M__s123,  mix_100M__s7
    # They were designed when the mixture curve was the headline. phase06 showed
    # perplexity is not the right headline at all -- grammar saturates at x4
    # while PPL keeps falling -- so refining the shape of a perplexity curve we
    # will not lead with is not worth the GPU. The comparisons that survive are
    # kept above: seeds on both contenders, and the matched-token control.
    # Restore them from git history if the mixture curve ever becomes load-bearing.
]

# phase02o results these replicate, so the summary can pool seeds.
SEED42_FROM_PHASE02O = {
    "real_only__s123": "real_only", "real_only__s7": "real_only",
    "mix_300M_real4x__s123": "mix_300M_real4x", "mix_300M_real4x__s7": "mix_300M_real4x",
    "mix_100M__s123": "mix_100M", "mix_100M__s7": "mix_100M",
}
# these two replicate a phase02v point rather than a phase02o one
SEED42_FROM_PHASE02V = {
    "real_only_4x__s123": "real_only_4x", "real_only_4x__s7": "real_only_4x",
}


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return {
        "exp": "phase02v_mixing_consolidation",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("phase02o's mix_300M_real4x=40.0 is one seed and confounds real "
                     "epochs, real fraction and run length. Separate them, and put "
                     "error bars on the curve."),
        "inherits_config_from": "phase02o_mixing_curve",
        "points": {},
    }


def save_results(r):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=2, ensure_ascii=False))


def train_one(name, data_dir, out_dir, seed):
    """phase02o.train_one with the seed exposed. Kept byte-identical otherwise;
    if phase02o's recipe ever changes, this must change with it."""
    import os
    extra = ["--compact_blocks"] if os.environ.get("TRAIN_COMPACT_BLOCKS") == "1" else []
    cmd = [base.PY, "train.py",
           "--tokenizer_path_or_id", base.TOKENIZER,
           "--train_dirs", data_dir, "--val_dirs", base.REAL_VAL,
           "--output_dir", str(out_dir), "--seq_len", str(base.SEQ_LEN),
           "--seed", str(seed),
           "--num_train_epochs", "1.0",
           "--per_device_train_batch_size", str(base.PER_DEVICE_BS),
           "--gradient_accumulation_steps", str(base.GRAD_ACCUM),
           "--per_device_eval_batch_size", "16",
           "--learning_rate", str(base.LR), "--warmup_ratio", str(base.WARMUP_RATIO),
           "--dim", str(base.DIM), "--n_layers", str(base.N_LAYERS),
           "--n_heads", str(base.N_HEADS), "--intermediate_size", str(base.FFN),
           "--no_gradient_checkpointing",
           "--save_strategy", "epoch", "--save_total_limit", "1",
           "--eval_strategy", "epoch", "--report_to", "none"] + extra
    import subprocess
    log = MODEL_ROOT / f"{name}.trainlog"
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0, str(log)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--skip-minimal-pairs", action="store_true")
    args = ap.parse_args()

    base.DATA_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base.TOKENIZER)
    res = load_results()
    bpb_real = base.bytes_per_token(tok, base.REAL_VAL)
    bpb_syn = base.bytes_per_token(tok, base.ARMC_VAL)
    res["config"] = {"bytes_per_token": {"real_val": round(bpb_real, 4),
                                         "armc_val": round(bpb_syn, 4)},
                     "matched_synth_budget": MATCHED_SYNTH_BUDGET}
    save_results(res)

    runs = RUNS if not args.only else [r for r in RUNS if r[0] in set(args.only.split(","))]
    for name, cfg, budget, inc_real, reps, seed in runs:
        if name in res["points"] and "primary" in res["points"][name]:
            print(f"[{name}] done, skipping", flush=True)
            continue
        print(f"=== {name} (cfg={cfg} seed={seed}) ===", flush=True)
        data_dir = base.prepare(cfg, budget, inc_real, reps, tok)
        ntok, exact = base.count_tokens(tok, data_dir)
        print(f"  {ntok:,} training tokens", flush=True)

        out_dir = MODEL_ROOT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        rc, secs, log = train_one(name, data_dir, out_dir, seed)
        if rc != 0:
            print(f"  FAILED rc={rc}; {log}", flush=True)
            res["points"][name] = {"failed": True, "log": log, "tokens": ntok}
            save_results(res)
            continue
        print(f"  trained {secs/60:.1f} min ({ntok/secs:,.0f} tok/s)", flush=True)

        prim = base.eval_ppl(out_dir, base.REAL_VAL, "real")
        diag = base.eval_ppl(out_dir, base.ARMC_VAL, "synthetic")
        mp = ({"skipped": "--skip-minimal-pairs"} if args.skip_minimal_pairs
              else base.score_minimal_pairs(out_dir, name))

        def pack(d, bb):
            ppl = d.get("perplexity") or d.get("ppl")
            if ppl is None:
                return d
            import math
            return {"ppl": ppl, "bits_per_byte": round(math.log(ppl) / (bb * math.log(2)), 4)}

        res["points"][name] = {
            "data_config": cfg, "seed": seed,
            "synthetic_budget": budget, "includes_real": inc_real,
            "real_repeats": reps, "tokens": ntok, "tokens_exact": exact,
            "tokens_per_param": round(ntok / base.PARAMS, 3),
            "train_seconds": round(secs, 1),
            "replicates_phase02o_point": SEED42_FROM_PHASE02O.get(name),
            "replicates_phase02v_point": SEED42_FROM_PHASE02V.get(name),
            "primary": pack(prim, bpb_real), "diagnostic": pack(diag, bpb_syn),
            "minimal_pairs": mp,
        }
        save_results(res)
        print(f"  REAL  {res['points'][name]['primary']}", flush=True)
        print(f"  PAIRS {mp}", flush=True)
        # phase02o keeps its checkpoints for later re-scoring; these are pure
        # replicates and controls, so only the final weights are worth the disk.
        for sub in out_dir.glob("checkpoint-*"):
            shutil.rmtree(sub, ignore_errors=True)

    print("PHASE02V COMPLETE", flush=True)


if __name__ == "__main__":
    main()
