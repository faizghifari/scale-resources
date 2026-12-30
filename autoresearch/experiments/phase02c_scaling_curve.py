"""Phase 02c: Arm C synthetic-data scaling curve, trained FROM SCRATCH.

THE QUESTION
------------
How far does synthetic Balinese data take a language model, and where does it
stop paying? Everything downstream depends on the answer: there is no point
spending money generating Arm A/B data at a budget the curve says is already
saturated, and no point running a mechanism ablation at a budget where no arm
has enough data to separate from another.

WHY FROM SCRATCH
----------------
Continued pretraining confounds the data effect with whatever the base
checkpoint already knew -- which is exactly what sank the earlier runs in this
project, where a from-scratch learning rate (2e-4) applied to a converged
checkpoint produced a "scaling curve" that was really a damage-recovery curve.
Training from random init isolates the contribution of the data itself.

DESIGN
------
Fixed model, varying data budget. One model configuration across every point, so
the only thing moving is the number of training tokens.

    dim 512, 8 layers, 8 heads, FFN 1376, vocab 16k (ban_16k, FROZEN)
    -> 25.3M non-embedding + 8.2M embedding (tied) = 33.5M parameters

That size is not arbitrary. Chinchilla-optimal for 33.5M parameters is ~670M
tokens (20 tok/param), and the cleaned Arm C corpus holds ~942M under this
tokenizer. The largest point on the curve therefore sits just past
compute-optimal rather than in the starved regime, so a flattening at the top is
evidence about the DATA and not an artifact of a model too small to absorb it.

Each run gets a cosine schedule over its OWN length. This matters: Hoffmann et
al. (2022) show that a cosine cycle mismatched to the training duration biases
every intermediate point, which is precisely the error that makes a scaling
curve unreliable.

EVALUATION -- two sets, and the distinction carries the result
    ban_clean_v3_val     PRIMARY. Held-out REAL Balinese, rebuilt in phase02e/g/i
                         after phase02d found the entire bali_hq_* family ~44%
                         contaminated (~25% English/German e-commerce keyword
                         spam, admitted because "ring" is a Balinese function
                         word). This is the only metric that answers the research
                         question, because transfer to real language is the goal.
                         Further passes removed Indonesian/Malay via a LID gate
                         (phase02g) and Kaskus-register slang (phase02i). The
                         tokenizer is the matching v3 rebuild.
    armc_val_5000        DIAGNOSTIC. Held-out synthetic, excluded from every
                         training budget. Distinguishes "learned nothing" from
                         "learned the synthetic distribution faithfully, but it
                         does not transfer" -- two outcomes that are
                         indistinguishable in the primary metric alone, and only
                         the second of which is informative about synthetic data.

Perplexities are converted to bits-per-byte, bpb = log2(PPL) / bytes_per_token,
measured per eval set. PPL is not comparable across tokenizers or across
document-length regimes; bpb is, and it keeps these numbers usable against the
8k/32k runs in later phases.

CONTROL
    real_only    the same model on the ~4M tokens of cleaned REAL Balinese (91,048 docs).
                 This is the floor the synthetic data has to beat to justify
                 its existence, and it is nearly free to run.

Checkpoints are deleted after their numbers are extracted (disk safety).

Writes: experiments/results/phase02c_scaling_curve.json  (incremental)
        exp/cache/phase02c_data/<point>/
"""
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_from_disk, Dataset
from transformers import AutoTokenizer

ROOT = Path("/home/haznitrama/scale-resources")
PY = str(ROOT / ".venv" / "bin" / "python")
TOKENIZER = str(ROOT / "models/tokenizers_v3/ban_16k")

ARMC = str(ROOT / "dataset/synthetic_gen_parallel_clean")
ARMC_SPLIT = "clean_v1"
ARMC_VAL_IDX = ROOT / "dataset/arms/c/val_5000_indices.json"
REAL_TRAIN = str(ROOT / "dataset/cpt/ban_clean_v3_train")
REAL_VAL = str(ROOT / "dataset/cpt/ban_clean_v3_val")
ARMC_VAL = str(ROOT / "dataset/arms/c/val_5000")

DATA_ROOT = ROOT / "autoresearch/exp/cache/phase02c_data"
MODEL_ROOT = ROOT / "autoresearch/exp/cache/phase02c_models"
RESULTS = ROOT / "autoresearch/experiments/results/phase02c_scaling_curve.json"

SEED = 42
SEQ_LEN = 512
DIM, N_LAYERS, N_HEADS, FFN = 512, 8, 8, 1376
LR = 6e-4
PER_DEVICE_BS = 16
GRAD_ACCUM = 2          # effective 16 x 2 x 512 = 16,384 tokens/optimizer step
WARMUP_RATIO = 0.02

# None = use the whole cleaned corpus
BUDGETS = [
    ("armc_10M", 10_000_000),
    ("armc_30M", 30_000_000),
    ("armc_100M", 100_000_000),
    ("armc_300M", 300_000_000),
    ("armc_full", None),
]
REAL_CONTROL = ("real_only", None)


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return {
        "exp": "phase02c_scaling_curve",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "tokenizer": TOKENIZER, "seq_len": SEQ_LEN,
            "arch": {"dim": DIM, "n_layers": N_LAYERS, "n_heads": N_HEADS,
                     "intermediate_size": FFN, "vocab_size": 16000},
            "params_total": 33_497_600, "params_non_embedding": 25_305_600,
            "chinchilla_optimal_tokens": 20 * 33_497_600,
            "lr": LR, "schedule": "cosine over each run's own length (Hoffmann et al. 2022)",
            "from_scratch": True,
            "primary_eval": REAL_VAL,
            "diagnostic_eval": ARMC_VAL,
        },
        "points": {},
    }


def save_results(r):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=2, ensure_ascii=False))


def bytes_per_token(tok, data_dir, n=2000):
    ds = load_from_disk(data_dir)
    texts = list(ds["text"])[:n]
    nb = sum(len(t.encode()) for t in texts)
    nt = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    return nb / nt


def prepare(name, budget, tok):
    """Subsample Arm C to a token budget, excluding the held-out synthetic val rows."""
    out_dir = DATA_ROOT / name
    if (out_dir / "dataset_info.json").exists() or (out_dir / "state.json").exists():
        ds = load_from_disk(str(out_dir))
        print(f"  [{name}] reusing {len(ds):,} docs", flush=True)
        return str(out_dir), None

    if name == "real_only":
        src = load_from_disk(REAL_TRAIN)
        texts = list(src["text"])
    else:
        ds = load_from_disk(ARMC)[ARMC_SPLIT]
        excluded = set(json.loads(ARMC_VAL_IDX.read_text()))
        avail = [i for i in range(len(ds)) if i not in excluded]
        rng = random.Random(SEED)
        rng.shuffle(avail)

        # measure tokens/doc on a sample, then take enough documents
        probe = ds.select(sorted(avail[:1500]))
        per_doc = statistics.mean(
            len(tok(t, add_special_tokens=False)["input_ids"]) for t in probe["balinese"]
        )
        if budget is None:
            take = avail
        else:
            take = avail[: min(len(avail), int(budget / per_doc))]
        print(f"  [{name}] {per_doc:.1f} tok/doc -> {len(take):,} docs", flush=True)
        texts = list(ds.select(sorted(take))["balinese"])

    Dataset.from_dict({"text": texts}).save_to_disk(str(out_dir))
    return str(out_dir), len(texts)


def count_tokens(tok, data_dir, sample=4000):
    ds = load_from_disk(data_dir)
    n = len(ds)
    texts = list(ds["text"])
    if n <= sample:
        return sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts), True
    idx = random.Random(0).sample(range(n), sample)
    m = statistics.mean(len(tok(texts[i], add_special_tokens=False)["input_ids"]) for i in idx)
    return int(m * n), False


def train_one(name, data_dir, out_dir):
    cmd = [
        PY, "train.py",
        "--tokenizer_path_or_id", TOKENIZER,
        "--train_dirs", data_dir,
        "--val_dirs", REAL_VAL,
        "--output_dir", str(out_dir),
        "--seq_len", str(SEQ_LEN),
        "--seed", str(SEED),
        "--num_train_epochs", "1.0",
        "--per_device_train_batch_size", str(PER_DEVICE_BS),
        "--gradient_accumulation_steps", str(GRAD_ACCUM),
        "--per_device_eval_batch_size", "16",
        "--learning_rate", str(LR),
        "--warmup_ratio", str(WARMUP_RATIO),
        # cosine is hardcoded in train.py:578 -- no CLI flag, and it is what we want:
        # each run's cycle spans its own length, per Hoffmann et al. (2022)
        "--dim", str(DIM), "--n_layers", str(N_LAYERS),
        "--n_heads", str(N_HEADS), "--intermediate_size", str(FFN),
        "--no_gradient_checkpointing",
        "--save_strategy", "epoch", "--save_total_limit", "1",
        "--eval_strategy", "epoch",
        "--report_to", "none",
    ]
    log = MODEL_ROOT / f"{name}.trainlog"
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0, str(log)


def eval_ppl(model_dir, data_dir, label):
    cmd = [
        PY, "eval_ppl.py",
        "--model_path_or_id", str(model_dir),
        "--tokenizer_path_or_id", TOKENIZER,
        "--data_dirs", data_dir,
        "--seq_len", str(SEQ_LEN),
        "--per_device_eval_batch_size", "16",
        "--report_to", "none",
    ]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    name = os.path.basename(str(model_dir).rstrip("/"))
    f = ROOT / "eval" / name / "final.json"
    if f.exists():
        d = json.loads(f.read_text())
        tgt = ROOT / "eval" / name / f"final__{label}.json"
        shutil.move(str(f), str(tgt))
        return d
    return {"error": r.stdout[-800:] + r.stderr[-800:]}


def run_point(name, budget, tok, bpb_real, bpb_syn, results):
    if name in results["points"] and "primary" in results["points"].get(name, {}):
        print(f"[{name}] already done, skipping", flush=True)
        return
    print(f"=== {name} ===", flush=True)
    data_dir, _ = prepare(name, budget, tok)
    ntok, exact = count_tokens(tok, data_dir)
    print(f"  {ntok:,} training tokens ({'exact' if exact else 'estimated'})", flush=True)

    out_dir = MODEL_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rc, secs, log = train_one(name, data_dir, out_dir)
    if rc != 0:
        print(f"  TRAIN FAILED rc={rc}; see {log}", flush=True)
        results["points"][name] = {"failed": True, "log": log, "tokens": ntok}
        save_results(results)
        return
    print(f"  trained in {secs/60:.1f} min ({ntok/secs:,.0f} tok/s)", flush=True)

    primary = eval_ppl(out_dir, REAL_VAL, "real")
    diag = eval_ppl(out_dir, ARMC_VAL, "synthetic")

    def pack(d, bpb_bytes):
        ppl = d.get("perplexity") or d.get("ppl")
        loss = d.get("loss") or d.get("eval_loss")
        e = {"ppl": ppl, "loss": loss}
        if ppl:
            e["bits_per_byte"] = round(math.log2(ppl) / bpb_bytes, 4)
        return e

    results["points"][name] = {
        "tokens": ntok, "tokens_exact": exact,
        "train_seconds": round(secs, 1), "tokens_per_second": round(ntok / secs, 1),
        "tokens_per_param": round(ntok / 33_497_600, 3),
        "primary": pack(primary, bpb_real),
        "diagnostic": pack(diag, bpb_syn),
    }
    save_results(results)
    print(f"  REAL  {results['points'][name]['primary']}", flush=True)
    print(f"  SYNTH {results['points'][name]['diagnostic']}", flush=True)

    shutil.rmtree(out_dir, ignore_errors=True)
    print("  checkpoints deleted", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None,
                    help="comma-separated point names to run (default: all)")
    args = ap.parse_args()

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    results = load_results()

    bpb_real = bytes_per_token(tok, REAL_VAL)
    bpb_syn = bytes_per_token(tok, ARMC_VAL)
    results["config"]["bytes_per_token"] = {
        "real_val": round(bpb_real, 4), "armc_val": round(bpb_syn, 4)
    }
    save_results(results)
    print(f"bytes/token  real_val={bpb_real:.4f}  armc_val={bpb_syn:.4f}", flush=True)

    points = [REAL_CONTROL] + BUDGETS
    if args.only:
        want = set(args.only.split(","))
        points = [p for p in points if p[0] in want]

    for name, budget in points:
        run_point(name, budget, tok, bpb_real, bpb_syn, results)

    print("\n=== CURVE ===", flush=True)
    print(f"{'point':14s}{'tokens':>14s}{'tok/param':>11s}{'REAL ppl':>11s}{'REAL bpb':>10s}{'SYN ppl':>10s}", flush=True)
    for name, _ in points:
        p = results["points"].get(name)
        if not p or p.get("failed"):
            continue
        print(f"{name:14s}{p['tokens']:>14,}{p['tokens_per_param']:>11.2f}"
              f"{p['primary'].get('ppl') or float('nan'):>11.3f}"
              f"{p['primary'].get('bits_per_byte') or float('nan'):>10.4f}"
              f"{p['diagnostic'].get('ppl') or float('nan'):>10.3f}", flush=True)
    print("PHASE02C COMPLETE", flush=True)


if __name__ == "__main__":
    main()
