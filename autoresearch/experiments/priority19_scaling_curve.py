"""Priority 19: fill out a Balinese HQ-only (no synthetic) data-scaling curve, per
the user's chosen validity-check approach ("fit our own data-scaling curve") to judge
whether our PPL numbers are behaving normally as training data scales, rather than
comparing against an incomparable GPT-2/English/large-corpus reference.

Existing anchor points (both already measured, same base checkpoint/recipe,
seq_len=512, HQ-only no synthetic):
  807,631 tokens  -> PPL 32.647 (eval/ban_D, single seed=42)
  ~10.9M tokens   -> PPL 28.682 (priority17, 5-seed mean, range 28.327-29.118)

This script adds 2 intermediate points (~2M, ~5M tokens), single seed=42 each
(matching ban_D's precedent -- kept cheap since the point is curve SHAPE, not tight
per-point confidence intervals) by taking increasingly large random subsamples of the
same dataset/cpt/bali_hq_no_val pool used for the 10.9M-token point.

Writes:
  exp/cache/e5_data_scaling/ban_{2M,5M}/
  experiments/results/priority19_scaling_curve.json
"""
import json
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import tiktoken
from datasets import load_from_disk, Dataset

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR

REPO_ROOT = Path("/home/haznitrama/scale-resources")
PY = str(REPO_ROOT / ".venv" / "bin" / "python")
BASE_CKPT = str(REPO_ROOT / "models" / "Balinese-SmallLM-FilteredAll")
HQ_FULL_PATH = "/home/haznitrama/scale-resources/dataset/cpt/bali_hq_no_val"
VAL_DIR = REPO_ROOT / "autoresearch" / "exp" / "cache" / "e5_data" / "ban_val"
DATA_OUT_ROOT = CACHE_DIR / "e5_data_scaling"
MODELS_OUT = REPO_ROOT / "autoresearch" / "exp" / "cache" / "e5_models_scaling"
RESULTS_PATH = REPO_ROOT / "autoresearch" / "experiments" / "results" / "priority19_scaling_curve.json"

SEED = 42
TARGET_TOKEN_BUDGETS = {"2M": 2_000_000, "5M": 5_000_000}

# existing anchor points, for the final combined curve
EXISTING_POINTS = [
    {"tokens": 807631, "ppl": 32.647, "n_seeds": 1, "source": "eval/ban_D"},
    {"tokens": 10900000, "ppl": 28.682, "n_seeds": 5, "source": "priority17"},
]


def get_encoding():
    try:
        return tiktoken.encoding_for_model("gpt-5-nano")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def prepare_data(label, target_tokens):
    out_dir = DATA_OUT_ROOT / f"ban_{label}"
    if out_dir.exists():
        print(f"[{label}] data already prepared at {out_dir}, skipping", flush=True)
        return out_dir
    hq = load_from_disk(HQ_FULL_PATH)
    n = len(hq)
    rng = random.Random(SEED)
    idx = list(range(n))
    rng.shuffle(idx)
    enc = get_encoding()
    texts, total_tok = [], 0
    for i in idx:
        t = hq[i]["text"]
        tok_n = len(enc.encode(t, disallowed_special=()))
        texts.append(t)
        total_tok += tok_n
        if total_tok >= target_tokens:
            break
    rng2 = random.Random(SEED + 2)
    rng2.shuffle(texts)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict({"text": texts}).save_to_disk(str(out_dir))
    print(f"[{label}] prepared {len(texts)} docs, ~{total_tok:,} tokens -> {out_dir}", flush=True)
    return out_dir


def run(cmd, **kw):
    print(f"$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(f"FAILED rc={r.returncode}\nSTDOUT(tail):{r.stdout[-3000:]}\nSTDERR(tail):{r.stderr[-3000:]}", flush=True)
    return r


def train_eval_one(label, data_dir):
    model_name = f"ban_scaling_{label}"
    out_dir = MODELS_OUT / model_name
    t0 = time.time()
    r = run([PY, "train.py",
             "--tokenizer_path_or_id", BASE_CKPT,
             "--init_from_path_or_id", BASE_CKPT,
             "--train_dirs", str(data_dir),
             "--val_dirs", str(VAL_DIR),
             "--output_dir", str(out_dir),
             "--seq_len", "512",
             "--num_train_epochs", "1",
             "--per_device_train_batch_size", "2",
             "--per_device_eval_batch_size", "2",
             "--gradient_accumulation_steps", "8",
             "--save_strategy", "epoch",
             "--eval_strategy", "epoch",
             "--disable_early_stopping",
             "--report_to", "none",
             "--seed", str(SEED),
             "--dataloader_num_workers", "2",
             "--run_name", model_name])
    train_elapsed = time.time() - t0
    if r.returncode != 0:
        return None, train_elapsed

    r_ppl = run([PY, "eval_ppl.py",
                 "--model_path_or_id", str(out_dir),
                 "--data_dirs", str(VAL_DIR),
                 "--seq_len", "512",
                 "--report_to", "none"])
    if r_ppl.returncode != 0:
        return None, train_elapsed

    ppl_path = REPO_ROOT / "eval" / model_name / "summary.json"
    entry = {"label": label, "train_elapsed_s": round(train_elapsed, 1)}
    if ppl_path.exists():
        ppl_data = json.loads(ppl_path.read_text())
        final = next((x for x in ppl_data if x.get("label") == "final"), ppl_data[0])
        entry["ppl"] = round(final["perplexity"], 3)
        entry["ppl_tokens"] = final["tokens"]

    if out_dir.exists():
        shutil.rmtree(out_dir)
        print(f"deleted checkpoint {out_dir} after extracting eval numbers", flush=True)

    return entry, train_elapsed


def main():
    results = []
    for label, target_tokens in TARGET_TOKEN_BUDGETS.items():
        print(f"=== {label} ({target_tokens:,} target tokens) ===", flush=True)
        data_dir = prepare_data(label, target_tokens)
        entry, elapsed = train_eval_one(label, data_dir)
        if entry is None:
            print(f"[{label}] FAILED", flush=True)
            continue
        print(f"[{label}] DONE ppl={entry.get('ppl')} tokens_actual={entry.get('ppl_tokens')} ({elapsed:.0f}s)", flush=True)
        results.append({"tokens": target_tokens, "ppl": entry.get("ppl"), "n_seeds": 1,
                         "source": f"priority19/{label}"})

    all_points = sorted(EXISTING_POINTS + results, key=lambda x: x["tokens"])
    out = {
        "exp": "priority19_scaling_curve",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"lang": "balinese", "seed": SEED, "data": "HQ-only, no synthetic, same base checkpoint/recipe throughout"},
        "scaling_curve_points": all_points,
        "notes": (
            "Balinese HQ-only (no synthetic) PPL vs. training-token-budget curve, same "
            "base checkpoint (models/Balinese-SmallLM-FilteredAll) and recipe "
            "(seq_len=512, 1 epoch) throughout. Points at 807,631 and ~10.9M tokens have "
            "prior-run provenance (eval/ban_D single-seed; priority17 5-seed mean). "
            "Intermediate ~2M/~5M points are new this run, single-seed=42 (matching "
            "ban_D's precedent, kept cheap since curve SHAPE across 4 points matters "
            "more here than tight per-point CIs)."
        ),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(all_points, indent=2), flush=True)
    print("PRIORITY19 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
