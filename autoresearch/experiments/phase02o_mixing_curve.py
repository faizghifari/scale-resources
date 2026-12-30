"""Phase 02o: does synthetic data help when MIXED with real data?

WHAT PHASE 02C ESTABLISHED, AND WHAT IT DID NOT
-----------------------------------------------
The synthetic-only scaling curve was decisive and negative:

    real_only    5.2M real tokens   -> real PPL   212.2   (bpb 1.755)
    armc_300M  302.6M synth tokens  -> real PPL 2,053.8   (bpb 2.498)

5.2M real tokens beat 302M synthetic ones by ~10x on real Balinese. The
diagnostic split showed this is not a failure to learn -- the same models reach
synthetic PPL 15.2 and are still improving -- but a failure to TRANSFER. The
model learns the Arm C distribution faithfully; that distribution is not
Balinese enough.

That rules out synthetic data as a REPLACEMENT for real data. It says nothing
about synthetic data as a SUPPLEMENT, which is the actually useful question and
the one the literature points at: Gerstgrasser et al. (2024) find that
accumulating synthetic alongside real avoids the model collapse that replacing
real with synthetic causes. Muennighoff et al. (2023) find repeating real data
is close to free up to ~4 epochs, which matters here because real Balinese is
capped at ~18M tokens and would otherwise be a rounding error in a large mix.

DESIGN
------
Two families at matched total budgets, so the mixing effect is separable from
the budget effect.

    synth_30M / synth_100M / synth_300M     synthetic only
    mix_30M  / mix_100M  / mix_300M         ALL real + that much synthetic
    real_only                                all real, no synthetic
    mix_300M_real4x                          real repeated 4x + 300M synthetic

At each budget, mix vs synth-only answers "does adding real help?", and
mix vs real_only answers "does adding synthetic help?" -- the question that
actually decides whether the whole Arm A/B/C programme is worth running.

mix_300M_real4x exists because at 300M synthetic, 18M real tokens are only 5.7%
of the mixture. If mixing fails at that ratio it could be dilution rather than a
property of the data, and upsampling is the cheap standard fix. Without this
point a null result would be uninterpretable.

Everything else is held identical to phase02c: same 33.5M-parameter model, same
seq_len, same LR, cosine over each run's own length, trained FROM SCRATCH so the
data effect is not confounded by a base checkpoint.

WHAT CHANGED SINCE PHASE 02C
    real data     5.2M -> 18.16M tokens (Wikisource, HPLT, GlotCC, per-source
                  rebuild). The real baseline is now 3.5x stronger, which makes
                  the comparison harsher and more honest.
    tokenizer     v3 -> v5, refitted on the larger corpus.
    eval          ban_clean_v5_val (identical to v4_val), decontaminated.

Perplexity is not comparable across tokenizers, so bits-per-byte carries any
comparison back to the phase02c numbers.

Writes: experiments/results/phase02o_mixing_curve.json (incremental)
"""
import argparse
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

from datasets import load_from_disk, Dataset
from transformers import AutoTokenizer

ROOT = Path("/home/haznitrama/scale-resources")
PY = str(ROOT / ".venv" / "bin" / "python")
TOKENIZER = str(ROOT / "models/tokenizers_v6/ban_16k")

ARMC = str(ROOT / "dataset/synthetic_gen_parallel_clean")
ARMC_SPLIT = "clean_v1"
ARMC_VAL_IDX = ROOT / "dataset/arms/c/val_5000_indices.json"
REAL_TRAIN = str(ROOT / "dataset/cpt/ban_clean_v6_train")
REAL_VAL = str(ROOT / "dataset/cpt/ban_clean_v6_val")
ARMC_VAL = str(ROOT / "dataset/arms/c/val_5000")

DATA_ROOT = ROOT / "autoresearch/exp/cache/phase02o_data"
MODEL_ROOT = ROOT / "autoresearch/exp/cache/phase02o_models"
RESULTS = ROOT / "autoresearch/experiments/results/phase02o_mixing_curve.json"

SEED = 42
SEQ_LEN = 512
DIM, N_LAYERS, N_HEADS, FFN = 512, 8, 8, 1376
LR = 6e-4
PER_DEVICE_BS = 16
GRAD_ACCUM = 2
WARMUP_RATIO = 0.02
PARAMS = 33_497_600

# (name, synthetic_token_budget, include_real, real_repeats)
POINTS = [
    ("real_only",       0,           True,  1),
    ("synth_30M",       30_000_000,  False, 0),
    ("mix_30M",         30_000_000,  True,  1),
    ("synth_100M",      100_000_000, False, 0),
    ("mix_100M",        100_000_000, True,  1),
    ("synth_300M",      300_000_000, False, 0),
    ("mix_300M",        300_000_000, True,  1),
    ("mix_300M_real4x", 300_000_000, True,  4),
    # Arm C at exactly 100M, real x4. Not a curve point -- it is the CONTROL for
    # the phase52 matched-budget comparison, where Arm A now exists at 100M. The
    # existing mix_100M point uses real x1, so it is not comparable.
    ("mix_100M_real4x", 100_000_000, True,  4),
    # saturation anchor: the whole cleaned Arm C corpus. phase02c's equivalent
    # point (armc_full) was OOM-killed materialising 1.54M documents as a Python
    # list; prepare() is Arrow-native now, so this is the surviving measurement
    # of where synthetic-only actually tops out.
    ("synth_full",      None,        False, 0),
    ("mix_full_real4x", None,        True,  4),
]


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return {
        "exp": "phase02o_mixing_curve",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("Phase 02c ruled out synthetic data as a REPLACEMENT for real "
                     "data (5.2M real beat 302M synthetic ~10x). This asks whether it "
                     "works as a SUPPLEMENT, which is the question that decides whether "
                     "the Arm A/B/C programme is worth running."),
        "config": {
            "tokenizer": TOKENIZER, "seq_len": SEQ_LEN, "from_scratch": True,
            "arch": {"dim": DIM, "n_layers": N_LAYERS, "n_heads": N_HEADS,
                     "intermediate_size": FFN, "vocab_size": 16000},
            "params_total": PARAMS, "lr": LR,
            "schedule": "cosine over each run's own length (Hoffmann et al. 2022)",
            "real_train": REAL_TRAIN, "primary_eval": REAL_VAL,
            "diagnostic_eval": ARMC_VAL,
        },
        "points": {},
    }


def save_results(r):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=2, ensure_ascii=False))


def bytes_per_token(tok, data_dir, n=2000):
    texts = list(load_from_disk(data_dir)["text"])[:n]
    nb = sum(len(t.encode()) for t in texts)
    nt = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    return nb / nt


def prepare(name, synth_budget, include_real, real_repeats, tok):
    out_dir = DATA_ROOT / name
    if (out_dir / "dataset_info.json").exists() or (out_dir / "state.json").exists():
        print(f"  [{name}] reusing", flush=True)
        return str(out_dir)

    # Arrow-native throughout: materialising these as Python lists OOM-killed
    # phase02c at the 1.54M-document point on a 23GB machine.
    from datasets import concatenate_datasets
    parts = []
    if include_real:
        real = load_from_disk(REAL_TRAIN)
        parts.extend([real] * real_repeats)
        print(f"  [{name}] real {len(real):,} docs x{real_repeats}", flush=True)

    if synth_budget is not False and (synth_budget is None or synth_budget > 0):
        ds = load_from_disk(ARMC)[ARMC_SPLIT]
        excluded = set(json.loads(ARMC_VAL_IDX.read_text()))
        avail = [i for i in range(len(ds)) if i not in excluded]
        rng = random.Random(SEED)
        rng.shuffle(avail)
        probe = ds.select(sorted(avail[:1500]))
        per_doc = statistics.mean(
            len(tok(t, add_special_tokens=False)["input_ids"]) for t in probe["balinese"])
        take = avail if synth_budget is None else avail[: min(len(avail), int(synth_budget / per_doc))]
        print(f"  [{name}] synth {per_doc:.0f} tok/doc -> {len(take):,} docs", flush=True)
        syn = ds.select(sorted(take))
        syn = syn.remove_columns([c for c in syn.column_names if c != "balinese"])
        syn = syn.rename_column("balinese", "text")
        parts.append(syn)

    combined = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
    combined = combined.shuffle(seed=SEED + 1)
    combined.save_to_disk(str(out_dir))
    return str(out_dir)


def count_tokens(tok, data_dir, sample=4000):
    """Estimate total tokens from a sample, WITHOUT materialising the dataset.

    The obvious `list(ds["text"])` pulls every document into a Python list to
    then read 4,000 of them. That was survivable on the original curve, but
    phase02v's high-repeat points are much larger -- real_only_28x is 4.07M rows
    and mix_300M_real16x is ~2.8M, several GB of Python strings on a 23GB box
    that is also holding a training run's dataloader. ds.select() reads only the
    sampled rows.
    """
    ds = load_from_disk(data_dir)
    n = len(ds)
    if n <= sample:
        total = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in ds["text"])
        return total, True
    idx = sorted(random.Random(0).sample(range(n), sample))
    m = statistics.mean(
        len(tok(t, add_special_tokens=False)["input_ids"]) for t in ds.select(idx)["text"])
    return int(m * n), False


def train_one(name, data_dir, out_dir):
    # TRAIN_COMPACT_BLOCKS=1 drops the redundant attention_mask/labels columns from
    # train.py's packed-block cache. Validated equivalent on real_only (see
    # scratchpad/validate_compact.sh); opt-in via env so the points measured before
    # it landed are reproduced exactly by default.
    extra = ["--compact_blocks"] if os.environ.get("TRAIN_COMPACT_BLOCKS") == "1" else []
    cmd = [PY, "train.py",
           "--tokenizer_path_or_id", TOKENIZER,
           "--train_dirs", data_dir, "--val_dirs", REAL_VAL,
           "--output_dir", str(out_dir), "--seq_len", str(SEQ_LEN), "--seed", str(SEED),
           "--num_train_epochs", "1.0",
           "--per_device_train_batch_size", str(PER_DEVICE_BS),
           "--gradient_accumulation_steps", str(GRAD_ACCUM),
           "--per_device_eval_batch_size", "16",
           "--learning_rate", str(LR), "--warmup_ratio", str(WARMUP_RATIO),
           "--dim", str(DIM), "--n_layers", str(N_LAYERS),
           "--n_heads", str(N_HEADS), "--intermediate_size", str(FFN),
           "--no_gradient_checkpointing",
           "--save_strategy", "epoch", "--save_total_limit", "1",
           "--eval_strategy", "epoch", "--report_to", "none"] + extra
    log = MODEL_ROOT / f"{name}.trainlog"
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0, str(log)


def eval_ppl(model_dir, data_dir, label):
    cmd = [PY, "eval_ppl.py", "--model_path_or_id", str(model_dir),
           "--tokenizer_path_or_id", TOKENIZER, "--data_dirs", data_dir,
           "--seq_len", str(SEQ_LEN), "--per_device_eval_batch_size", "16",
           "--report_to", "none"]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    nm = os.path.basename(str(model_dir).rstrip("/"))
    f = ROOT / "eval" / nm / "final.json"
    if f.exists():
        d = json.loads(f.read_text())
        shutil.move(str(f), str(ROOT / "eval" / nm / f"final__{label}.json"))
        return d
    return {"error": (r.stdout[-600:] + r.stderr[-600:])}


def score_minimal_pairs(model_dir, tag):
    """Run phase02p on this checkpoint. Returns the structural subset plus
    per-phenomenon accuracy; the structural subset is the number that matters,
    since three of the five phenomena are solvable by word frequency alone."""
    pairs = ROOT / "dataset/eval/ban_minimal_pairs"
    if not pairs.exists():
        return {"skipped": "minimal pair set not built"}
    cmd = [PY, "autoresearch/experiments/phase02p_score_minimal_pairs.py",
           "--model_path", str(model_dir), "--tokenizer_path", TOKENIZER,
           "--batch_size", "32", "--tag", f"phase02o_{tag}"]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    f = ROOT / f"autoresearch/experiments/results/phase02p_minimal_pairs__phase02o_{tag}.json"
    if not f.exists():
        return {"error": (r.stdout[-400:] + r.stderr[-400:])}
    d = json.loads(f.read_text())
    return {"structural_acc": d.get("structural_only", {}).get("acc_sum_logprob"),
            "overall_acc": d.get("overall", {}).get("acc_sum_logprob"),
            "per_phenomenon": {k: v["acc_sum_logprob"]
                               for k, v in d.get("per_phenomenon", {}).items()},
            "unigram_structural_baseline": 0.500}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    res = load_results()
    bpb_real = bytes_per_token(tok, REAL_VAL)
    bpb_syn = bytes_per_token(tok, ARMC_VAL)
    res["config"]["bytes_per_token"] = {"real_val": round(bpb_real, 4),
                                        "armc_val": round(bpb_syn, 4)}
    save_results(res)
    print(f"bytes/token real={bpb_real:.4f} synth={bpb_syn:.4f}", flush=True)

    pts = POINTS if not args.only else [p for p in POINTS if p[0] in set(args.only.split(","))]
    for name, budget, inc_real, reps in pts:
        if name in res["points"] and "primary" in res["points"][name]:
            print(f"[{name}] done, skipping", flush=True)
            continue
        print(f"=== {name} ===", flush=True)
        data_dir = prepare(name, budget, inc_real, reps, tok)
        ntok, exact = count_tokens(tok, data_dir)
        print(f"  {ntok:,} training tokens", flush=True)

        out_dir = MODEL_ROOT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        rc, secs, log = train_one(name, data_dir, out_dir)
        if rc != 0:
            print(f"  FAILED rc={rc}; {log}", flush=True)
            res["points"][name] = {"failed": True, "log": log, "tokens": ntok}
            save_results(res)
            continue
        print(f"  trained {secs/60:.1f} min ({ntok/secs:,.0f} tok/s)", flush=True)

        prim = eval_ppl(out_dir, REAL_VAL, "real")
        diag = eval_ppl(out_dir, ARMC_VAL, "synthetic")
        mp = score_minimal_pairs(out_dir, name)

        def pack(d, bb):
            ppl = d.get("perplexity") or d.get("ppl")
            e = {"ppl": ppl, "loss": d.get("loss") or d.get("eval_loss")}
            if ppl:
                e["bits_per_byte"] = round(math.log2(ppl) / bb, 4)
            return e

        res["points"][name] = {
            "synthetic_budget": budget, "includes_real": inc_real,
            "real_repeats": reps, "tokens": ntok, "tokens_exact": exact,
            "tokens_per_param": round(ntok / PARAMS, 3),
            "train_seconds": round(secs, 1),
            "primary": pack(prim, bpb_real), "diagnostic": pack(diag, bpb_syn),
            "minimal_pairs": mp,
        }
        save_results(res)
        print(f"  REAL  {res['points'][name]['primary']}", flush=True)
        print(f"  SYNTH {res['points'][name]['diagnostic']}", flush=True)
        print(f"  PAIRS {mp}", flush=True)
        # checkpoint retained on purpose (~134MB each) so the minimal-pair set can
        # be re-scored later with harder perturbations without retraining
        for sub in out_dir.glob("checkpoint-*"):
            shutil.rmtree(sub, ignore_errors=True)

    print(f"\n{'point':18s}{'tokens':>13s}{'REAL ppl':>11s}{'REAL bpb':>10s}{'SYN ppl':>10s}", flush=True)
    for name, _, _, _ in pts:
        p = res["points"].get(name)
        if not p or p.get("failed"):
            continue
        print(f"{name:18s}{p['tokens']:>13,}{p['primary'].get('ppl') or float('nan'):>11.1f}"
              f"{p['primary'].get('bits_per_byte') or float('nan'):>10.4f}"
              f"{p['diagnostic'].get('ppl') or float('nan'):>10.2f}", flush=True)
    print("PHASE02O COMPLETE", flush=True)


if __name__ == "__main__":
    main()
