"""Priority 18: first-ever Cirebonese base checkpoint, trained from scratch, per
user's suggestion to leverage Javanese HQ data as augmentation (Cirebonese is widely
considered a Javanese dialect -- same rationale already used for priority7's
discriminator). This has been the single standing blocker for ALL Cirebonese
downstream (E5-equivalent) evaluation all session (synthetic_generation_findings.md
Section 5: "there is no Cirebonese base checkpoint anywhere on disk").

Data mix (user's explicit choice among 3 options -- "moderate, ~10x"): full Cirebonese
HQ corpus (dataset/cpt/cbn_hq_no_val, 1,605 docs, ~1.02M tokens) + a ~10x random
subsample of Javanese HQ (dataset/cpt/jav_cpt, 729,250 docs, ~49.2M tokens available;
subsampled to ~10.2M tokens here) -- Cirebonese stays a meaningful fraction (~9%)
rather than being drowned out (0.98M/49.2M = ~2% if all Javanese were used), while
still getting real transfer-learning signal from the much larger related corpus.

Architecture matches the established recipe exactly for comparability (LLaMA,
dim=768, n_layers=16, n_heads=12, vocab_size=32000 -- train.py's defaults, same as
models/Balinese-SmallLM-FilteredAll-stage1's config.json). Tokenizer trained fresh
(train_tokenizer.py) on the SAME combined corpus -- the Balinese tokenizer's vocab
isn't tuned for Cirebonese/Javanese.

IMPORTANT: GPU-heavy steps (train.py) must NOT run concurrently with any other GPU
job on this shared host (project's standing D013 rule). This script's tokenizer
training (--stage tokenizer) is CPU-only and safe to run any time; the model-training
stage (--stage train) must only be launched once nvidia-smi confirms no other heavy
job is active.

No Cirebonese MCQA/MMLU dataset exists anywhere in this project -- eval is PPL-only
(dataset/cpt/cbn_valid_hq_1000), a real limitation, noted rather than worked around.
Single seed (42) for this initial run -- a full 5-seed sweep would multiply the
~1.7h-estimated from-scratch training cost, deferred unless the result looks
borderline enough to warrant it.

Writes:
  exp/cache/cbn_jav_mix/tokenizer_data/ (combined corpus for tokenizer training)
  exp/cache/cbn_jav_mix/train_data/ (same combined corpus, for LM training)
  models/Cirebonese-SmallLM-JavMix10x/ (tokenizer, then final trained model)
  experiments/results/priority18_cirebonese_from_scratch.json
"""
import argparse
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import tiktoken
from datasets import load_from_disk, Dataset

REPO_ROOT = Path("/home/haznitrama/scale-resources")
PY = str(REPO_ROOT / ".venv" / "bin" / "python")
CBN_HQ_PATH = "/home/haznitrama/scale-resources/dataset/cpt/cbn_hq_no_val"
JAV_PATH = "/home/haznitrama/scale-resources/dataset/cpt/jav_cpt"
CBN_VAL_PATH = "/home/haznitrama/scale-resources/dataset/cpt/cbn_valid_hq_1000"
MIX_DIR = REPO_ROOT / "autoresearch" / "exp" / "cache" / "cbn_jav_mix"
TRAIN_DATA_DIR = MIX_DIR / "train_data"
MODEL_OUT = REPO_ROOT / "models" / "Cirebonese-SmallLM-JavMix10x"
RESULTS_PATH = REPO_ROOT / "autoresearch" / "experiments" / "results" / "priority18_cirebonese_from_scratch.json"

SEED = 42
JAV_RATIO = 10.0  # Javanese tokens ~= 10x Cirebonese tokens
N_EPOCHS = 5  # matches the established from-scratch precedent (stage1 recipe)


def get_encoding():
    try:
        return tiktoken.encoding_for_model("gpt-5-nano")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def prepare_corpus():
    if TRAIN_DATA_DIR.exists():
        print(f"train data already prepared at {TRAIN_DATA_DIR}, skipping", flush=True)
        return
    enc = get_encoding()
    cbn = load_from_disk(CBN_HQ_PATH)
    cbn_texts = list(cbn["text"])
    cbn_sample_idx = random.Random(SEED).sample(range(len(cbn_texts)), min(500, len(cbn_texts)))
    cbn_avg = sum(len(enc.encode(cbn_texts[i], disallowed_special=())) for i in cbn_sample_idx) / len(cbn_sample_idx)
    cbn_tokens_est = cbn_avg * len(cbn_texts)
    print(f"cbn: {len(cbn_texts)} docs, est_tokens={cbn_tokens_est:,.0f}", flush=True)

    jav = load_from_disk(JAV_PATH)
    n_jav = len(jav)
    jav_sample_idx = random.Random(SEED + 1).sample(range(n_jav), min(500, n_jav))
    jav_avg = sum(len(enc.encode(jav[int(i)]["text"], disallowed_special=())) for i in jav_sample_idx) / len(jav_sample_idx)
    target_jav_tokens = cbn_tokens_est * JAV_RATIO
    n_jav_docs_needed = min(n_jav, int(target_jav_tokens / jav_avg))
    rng = random.Random(SEED + 2)
    jav_idx = rng.sample(range(n_jav), n_jav_docs_needed)
    jav_texts = [jav[int(i)]["text"] for i in jav_idx]
    jav_tokens_est = jav_avg * len(jav_texts)
    print(f"jav subsample: {len(jav_texts)}/{n_jav} docs, est_tokens={jav_tokens_est:,.0f} "
          f"(target ratio {JAV_RATIO}x cbn)", flush=True)

    combined = cbn_texts + jav_texts
    rng2 = random.Random(SEED + 3)
    rng2.shuffle(combined)
    total_est_tokens = cbn_tokens_est + jav_tokens_est
    print(f"combined corpus: {len(combined)} docs, est_total_tokens={total_est_tokens:,.0f}, "
          f"cbn_share={100*cbn_tokens_est/total_est_tokens:.1f}%", flush=True)

    TRAIN_DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict({"text": combined}).save_to_disk(str(TRAIN_DATA_DIR))
    print(f"wrote {TRAIN_DATA_DIR}", flush=True)

    # also prep a small val set copy (not strictly needed to copy, but keep consistent naming)
    summary = {"cbn_docs": len(cbn_texts), "cbn_tokens_est": round(cbn_tokens_est),
               "jav_docs": len(jav_texts), "jav_tokens_est": round(jav_tokens_est),
               "combined_docs": len(combined), "combined_tokens_est": round(total_est_tokens),
               "cbn_share_pct": round(100*cbn_tokens_est/total_est_tokens, 1)}
    (MIX_DIR / "corpus_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def train_tokenizer():
    tok_dir = MODEL_OUT
    if (tok_dir / "tokenizer.json").exists():
        print(f"tokenizer already trained at {tok_dir}, skipping", flush=True)
        return
    tok_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run(
        [PY, "train_tokenizer.py",
         "--train_dirs", str(TRAIN_DATA_DIR),
         "--output_dir", str(tok_dir),
         "--vocab_size", "32000",
         "--seed", str(SEED)],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    print(r.stdout[-3000:], flush=True)
    if r.returncode != 0:
        print(f"TOKENIZER TRAINING FAILED\n{r.stderr[-3000:]}", flush=True)
        sys.exit(1)
    print(f"tokenizer trained in {time.time()-t0:.0f}s -> {tok_dir}", flush=True)


def train_model():
    t0 = time.time()
    r = subprocess.run(
        [PY, "train.py",
         "--tokenizer_path_or_id", str(MODEL_OUT),
         "--train_dirs", str(TRAIN_DATA_DIR),
         "--val_dirs", CBN_VAL_PATH,
         "--output_dir", str(MODEL_OUT),
         "--seq_len", "512",
         "--num_train_epochs", str(N_EPOCHS),
         "--per_device_train_batch_size", "2",
         "--per_device_eval_batch_size", "2",
         "--gradient_accumulation_steps", "8",
         "--save_strategy", "epoch",
         "--eval_strategy", "epoch",
         "--disable_early_stopping",
         "--report_to", "none",
         "--seed", str(SEED),
         "--dataloader_num_workers", "2",
         "--run_name", "cbn_from_scratch_javmix10x"],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    elapsed = time.time() - t0
    print(r.stdout[-5000:], flush=True)
    if r.returncode != 0:
        print(f"MODEL TRAINING FAILED\n{r.stderr[-5000:]}", flush=True)
        return None, elapsed
    print(f"model trained in {elapsed:.0f}s", flush=True)
    return str(MODEL_OUT), elapsed


def eval_model():
    r = subprocess.run(
        [PY, "eval_ppl.py",
         "--model_path_or_id", str(MODEL_OUT),
         "--data_dirs", CBN_VAL_PATH,
         "--seq_len", "512",
         "--report_to", "none"],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    print(r.stdout[-3000:], flush=True)
    if r.returncode != 0:
        print(f"EVAL FAILED\n{r.stderr[-3000:]}", flush=True)
        return None
    ppl_path = REPO_ROOT / "eval" / "Cirebonese-SmallLM-JavMix10x" / "summary.json"
    if ppl_path.exists():
        ppl_data = json.loads(ppl_path.read_text())
        final = next((x for x in ppl_data if x.get("label") == "final"), ppl_data[0])
        return {"ppl": round(final["perplexity"], 3), "ppl_tokens": final["tokens"]}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "tokenizer", "train", "eval", "all"], default="all")
    args = ap.parse_args()

    corpus_summary = None
    if args.stage in ("prep", "all"):
        corpus_summary = prepare_corpus()
    if args.stage in ("tokenizer", "all"):
        train_tokenizer()
    if args.stage in ("train", "all"):
        model_path, train_elapsed = train_model()
        if model_path is None:
            return
    if args.stage in ("eval", "all"):
        eval_result = eval_model()
        out = {
            "exp": "priority18_cirebonese_from_scratch",
            "created": datetime.now(timezone.utc).isoformat(),
            "config": {
                "jav_ratio": JAV_RATIO, "n_epochs": N_EPOCHS, "seed": SEED,
                "arch": "llama, dim=768, n_layers=16, n_heads=12, vocab_size=32000 (train.py defaults)",
                "tokenizer": "freshly trained BPE, 32k vocab, on the combined cbn+jav corpus",
            },
            "corpus_summary": corpus_summary,
            "eval": eval_result,
            "notes": (
                "First-ever Cirebonese base checkpoint (from scratch, no prior "
                "Cirebonese checkpoint existed anywhere in this project). Trained on "
                "full Cirebonese HQ (~1.02M tokens) + a 10x Javanese HQ subsample "
                "(~10.2M tokens, per user's explicit ratio choice among 3 options), "
                "leveraging the Cirebonese-as-Javanese-dialect relationship already "
                "used elsewhere in this project (priority7's discriminator). "
                "PPL-only eval -- no Cirebonese MCQA/MMLU dataset exists in this "
                "project. Single seed (42) -- exploratory first run, not a 5-seed "
                "statistical comparison like the Balinese arms."
            ),
        }
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
        print("PRIORITY18 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
