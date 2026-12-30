"""Phase 05: does the real-upweighting mixing result replicate on Cirebonese?

WHY CIREBONESE IS THE RIGHT SECOND LANGUAGE
-------------------------------------------
Not as a formality. Cirebonese has 14x less real text than Balinese:

    Balinese    ban_clean_v6_train      13,040,330 tokens
    Cirebonese  cbn_expanded_v4_train      987,223 tokens

That turns the replication into a real test of the MECHANISM, because the two
candidate explanations for phase02o's headline make opposite predictions here.

phase02o found, at a 300M-token synthetic budget:

    real x1  ->  ratio  23:1  ->  real PPL 111.4
    real x4  ->  ratio 5.8:1  ->  real PPL  40.0     <- best on the curve

Two readings of that:

  RATIO       what matters is the real:synthetic proportion in the mixture, and
              ~6:1 is where it wants to be. Cirebonese has 13x less real text,
              so at a fixed synthetic budget it needs ~13x MORE repeats to reach
              the same proportion.
  EPOCHS      what matters is seeing real data ~4 times, per Muennighoff et al.
              (2023) on data-constrained scaling, and the ratio is incidental.
              Cirebonese should then peak at x4 too, exactly like Balinese, and
              degrade beyond it.

At the 100M synthetic budget used here the two predictions separate cleanly:

    repeats     real tokens    ratio      RATIO says     EPOCHS says
    x1            0.99M        101:1
    x4            3.95M         25:1                     <- peak here
    x16          15.8M         6.3:1      <- peak here
    x32          31.6M         3.2:1
    x64          63.2M         1.6:1

phase02v runs the same fork on Balinese (repeats 1/2/4/8/16 at 300M). If both
languages peak at the same RATIO the mechanism is proportional; if both peak at
x4 it is epochs. If they disagree, neither story survives and the result is
about Balinese specifically -- which is worth knowing before anything is
claimed about low-resource languages in general.

100M rather than 300M synthetic: it keeps the largest run at ~163M tokens, and
Balinese's mix_100M was already near-optimal among the x1 points, so nothing
about the comparison needs the bigger budget.

WHAT IS DIFFERENT FROM THE BALINESE RUNS, AND WHY
-------------------------------------------------
  tokenizer      models/tokenizers_v6/cbn_only_16k -- the monolingual-on-target
                 analogue of ban_16k. The cbn_jav variant mixes in Javanese and
                 would confound the comparison with a second language's data.
  no minimal     dataset/eval/ has ban_minimal_pairs only. The builder is
  pairs          Balinese-hardcoded (target_lexicon("balinese"), Balinese-specific
                 perturbations) and the Cirebonese val set is 399 documents,
                 too thin to cut 1,000 pairs per phenomenon from. So this phase
                 reports perplexity and bits-per-byte only. Stated as a
                 limitation rather than worked around.
  eval size      cbn_expanded_v4_val is 399 docs / 68,843 tokens. Small, so
                 treat differences under a few percent as noise.

Everything else is held to phase02o: 33.5M parameters, from scratch, seq_len
512, LR 6e-4, cosine over each run's own length, one epoch.

Writes: experiments/results/phase05_cirebonese_mixing.json
"""
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))
import phase02o_mixing_curve as base  # noqa: E402

PY = base.PY
TOKENIZER = str(ROOT / "models/tokenizers_v6/cbn_only_16k")
REAL_TRAIN = str(ROOT / "dataset/cpt/cbn_expanded_v4_train")
REAL_VAL = str(ROOT / "dataset/cpt/cbn_expanded_v4_val")
SYNTH_FIELD = "cirebonese"

DATA_ROOT = ROOT / "autoresearch/exp/cache/phase05_data"
MODEL_ROOT = ROOT / "autoresearch/exp/cache/phase05_models"
RESULTS = ROOT / "autoresearch/experiments/results/phase05_cirebonese_mixing.json"

SEED = 42
SYNTH_BUDGET = 100_000_000

# (name, synth_budget, include_real, real_repeats)
POINTS = [
    ("cbn_real_only",       0,             True,  1),
    ("cbn_real_only_4x",    0,             True,  4),
    ("cbn_synth_100M",      SYNTH_BUDGET,  False, 0),
    ("cbn_mix_100M_real1x", SYNTH_BUDGET,  True,  1),
    ("cbn_mix_100M_real4x", SYNTH_BUDGET,  True,  4),
    ("cbn_mix_100M_real16x", SYNTH_BUDGET, True,  16),
    ("cbn_mix_100M_real32x", SYNTH_BUDGET, True,  32),
    ("cbn_mix_100M_real64x", SYNTH_BUDGET, True,  64),
]


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return {
        "exp": "phase05_cirebonese_mixing",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("Does real-upweighting inside a synthetic-heavy mixture replicate "
                     "on a language with 14x less real text, and does it peak at the "
                     "same RATIO (proportional mechanism) or the same REPEAT COUNT "
                     "(epoch mechanism)?"),
        "prediction_ratio_hypothesis": "peak at x16 (6.3:1, matching Balinese's 5.8:1)",
        "prediction_epoch_hypothesis": "peak at x4, degrading beyond",
        "config": {"tokenizer": TOKENIZER, "from_scratch": True,
                   "real_train": REAL_TRAIN, "real_val": REAL_VAL,
                   "synth_field": SYNTH_FIELD, "synth_budget": SYNTH_BUDGET,
                   "arch": {"dim": base.DIM, "n_layers": base.N_LAYERS,
                            "n_heads": base.N_HEADS, "intermediate_size": base.FFN},
                   "limitation": ("no Cirebonese minimal-pair set exists; perplexity "
                                  "and bits-per-byte only")},
        "points": {},
    }


def save(r):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=2, ensure_ascii=False))


def prepare(name, synth_budget, include_real, real_repeats, tok):
    """Mirrors phase02o.prepare, but reading the cirebonese column."""
    from datasets import load_from_disk, concatenate_datasets
    out_dir = DATA_ROOT / name
    if (out_dir / "dataset_info.json").exists() or (out_dir / "state.json").exists():
        print(f"  [{name}] reusing", flush=True)
        return str(out_dir)

    parts = []
    if include_real:
        real = load_from_disk(REAL_TRAIN)
        real = real.remove_columns([c for c in real.column_names if c != "text"])
        parts.extend([real] * real_repeats)
        print(f"  [{name}] real {len(real):,} docs x{real_repeats}", flush=True)

    if synth_budget:
        ds = load_from_disk(str(base.ARMC))[base.ARMC_SPLIT]
        excluded = set(json.loads(base.ARMC_VAL_IDX.read_text()))
        avail = [i for i in range(len(ds)) if i not in excluded]
        rng = random.Random(SEED)
        rng.shuffle(avail)
        probe = ds.select(sorted(avail[:1500]))
        per_doc = statistics.mean(
            len(tok(t, add_special_tokens=False)["input_ids"])
            for t in probe[SYNTH_FIELD] if t and t.strip())
        take = avail[: min(len(avail), int(synth_budget / per_doc))]
        print(f"  [{name}] synth {per_doc:.0f} tok/doc -> {len(take):,} docs", flush=True)
        syn = ds.select(sorted(take))
        syn = syn.remove_columns([c for c in syn.column_names if c != SYNTH_FIELD])
        syn = syn.rename_column(SYNTH_FIELD, "text")
        syn = syn.filter(lambda x: bool(x["text"] and x["text"].strip()))
        parts.append(syn)

    combined = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
    combined = combined.shuffle(seed=SEED + 1)
    combined.save_to_disk(str(out_dir))
    return str(out_dir)


def train_one(name, data_dir, out_dir):
    extra = ["--compact_blocks"] if os.environ.get("TRAIN_COMPACT_BLOCKS") == "1" else []
    cmd = [PY, "train.py",
           "--tokenizer_path_or_id", TOKENIZER,
           "--train_dirs", data_dir, "--val_dirs", REAL_VAL,
           "--output_dir", str(out_dir), "--seq_len", str(base.SEQ_LEN),
           "--seed", str(SEED), "--num_train_epochs", "1.0",
           "--per_device_train_batch_size", str(base.PER_DEVICE_BS),
           "--gradient_accumulation_steps", str(base.GRAD_ACCUM),
           "--per_device_eval_batch_size", "16",
           "--learning_rate", str(base.LR), "--warmup_ratio", str(base.WARMUP_RATIO),
           "--dim", str(base.DIM), "--n_layers", str(base.N_LAYERS),
           "--n_heads", str(base.N_HEADS), "--intermediate_size", str(base.FFN),
           "--no_gradient_checkpointing",
           "--save_strategy", "epoch", "--save_total_limit", "1",
           "--eval_strategy", "epoch", "--report_to", "none"] + extra
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    log = MODEL_ROOT / f"{name}.trainlog"
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0, str(log)


def eval_ppl(model_dir, data_dir, label):
    cmd = [PY, "eval_ppl.py", "--model_path_or_id", str(model_dir),
           "--tokenizer_path_or_id", TOKENIZER, "--data_dirs", data_dir,
           "--seq_len", str(base.SEQ_LEN), "--per_device_eval_batch_size", "16",
           "--report_to", "none"]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    nm = os.path.basename(str(model_dir).rstrip("/"))
    f = ROOT / "eval" / nm / "final.json"
    if f.exists():
        d = json.loads(f.read_text())
        shutil.move(str(f), str(ROOT / "eval" / nm / f"final__{label}.json"))
        return d
    return {"error": (r.stdout[-600:] + r.stderr[-600:])}


def main():
    from transformers import AutoTokenizer
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    res = load_results()
    bpb_real = base.bytes_per_token(tok, REAL_VAL)
    res["config"]["bytes_per_token_real_val"] = round(bpb_real, 4)
    save(res)

    for name, budget, inc_real, reps in POINTS:
        if name in res["points"] and "primary" in res["points"][name]:
            print(f"[{name}] done, skipping", flush=True)
            continue
        print(f"=== {name} ===", flush=True)
        data_dir = prepare(name, budget, inc_real, reps, tok)
        ntok, exact = base.count_tokens(tok, data_dir)
        print(f"  {ntok:,} training tokens", flush=True)

        out_dir = MODEL_ROOT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        rc, secs, log = train_one(name, data_dir, out_dir)
        if rc != 0:
            res["points"][name] = {"failed": True, "log": log, "tokens": ntok}
            save(res)
            print(f"  FAILED rc={rc}; {log}", flush=True)
            continue

        prim = eval_ppl(out_dir, REAL_VAL, "real")
        ppl = prim.get("perplexity") or prim.get("ppl")
        real_tokens = 987_223 * reps if inc_real else 0
        res["points"][name] = {
            "synthetic_budget": budget, "includes_real": inc_real,
            "real_repeats": reps, "tokens": ntok, "tokens_exact": exact,
            "real_tokens": real_tokens,
            "synth_to_real_ratio": (round((ntok - real_tokens) / real_tokens, 2)
                                    if real_tokens else None),
            "train_seconds": round(secs, 1),
            "primary": ({"ppl": ppl,
                         "bits_per_byte": round(math.log(ppl) / (bpb_real * math.log(2)), 4)}
                        if ppl else prim),
        }
        save(res)
        print(f"  REAL {res['points'][name]['primary']}", flush=True)
        for sub in out_dir.glob("checkpoint-*"):
            shutil.rmtree(sub, ignore_errors=True)

    print(f"\n{'point':24s}{'tokens':>13s}{'ratio':>9s}{'PPL':>10s}{'bpb':>9s}", flush=True)
    for name, _, _, _ in POINTS:
        p = res["points"].get(name)
        if not p or p.get("failed"):
            continue
        r = p.get("synth_to_real_ratio")
        print(f"{name:24s}{p['tokens']:>13,}{(f'{r}:1' if r else '-'):>9s}"
              f"{p['primary'].get('ppl', float('nan')):>10.1f}"
              f"{p['primary'].get('bits_per_byte', float('nan')):>9.4f}", flush=True)
    print("PHASE05 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
