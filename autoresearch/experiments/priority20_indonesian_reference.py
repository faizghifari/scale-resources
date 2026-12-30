"""Priority 20: same-recipe Indonesian reference model, per the user's chosen
validity-check approach -- the only truly apples-to-apples comparison available for
judging whether our Balinese/Cirebonese PPL numbers are "on track." Indonesian is a
real, comparatively high-resource sibling language (605,224 docs / ~342.5M tokens
available, dataset/id_hq/id_hq_data_dedup_filtered) that we can train with the EXACT
SAME architecture, from-scratch recipe, and eval protocol used for Cirebonese
(priority18) -- differing only in language/data richness.

Token budget matched to our best Balinese HQ-only data point (priority17, ~10.9M
tokens) for direct comparability: if Indonesian PPL at the same token budget is in
the same ballpark as Balinese's 28.682, that's evidence we're getting about as much
out of the data as the recipe allows (Balinese isn't uniquely broken). If Indonesian
is dramatically lower, that's evidence there's real headroom being left on the table
for Balinese/Cirebonese specifically (tokenizer, data quality, or recipe issues).

No pre-existing Indonesian held-out validation split exists in this project -- built
one here (5,000 docs, mirroring dataset/cpt/bali_valid_hq_5000's construction:
held out BEFORE any training subsampling, verified zero overlap with the training
pool).

Architecture matches priority18/the established recipe exactly (LLaMA, dim=768,
n_layers=16, n_heads=12, vocab_size=32000, train.py defaults). Tokenizer trained
fresh on the Indonesian training corpus. 5 epochs, single seed=42 (matching
priority18/ban_D precedent).

Writes:
  dataset/cpt/id_valid_hq_5000/ (new held-out validation split, reusable in future)
  exp/cache/id_reference/train_data/ (~10.9M-token training subsample, excludes val)
  models/Indonesian-SmallLM-Reference10M/ (tokenizer, then trained model)
  experiments/results/priority20_indonesian_reference.json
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
ID_HQ_PATH = "/home/haznitrama/scale-resources/dataset/id_hq/id_hq_data_dedup_filtered"
ID_VAL_OUT = Path("/home/haznitrama/scale-resources/dataset/cpt/id_valid_hq_5000")
TRAIN_DATA_DIR = REPO_ROOT / "autoresearch" / "exp" / "cache" / "id_reference" / "train_data"
MODEL_OUT = REPO_ROOT / "models" / "Indonesian-SmallLM-Reference10M"
RESULTS_PATH = REPO_ROOT / "autoresearch" / "experiments" / "results" / "priority20_indonesian_reference.json"

SEED = 42
N_VAL = 5000
TARGET_TRAIN_TOKENS = 10_900_000  # matched to priority17's Balinese HQ-only point
N_EPOCHS = 5
BALINESE_REFERENCE_PPL = 28.682  # priority17, 5-seed mean, for the comparison table


def get_encoding():
    try:
        return tiktoken.encoding_for_model("gpt-5-nano")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def prepare_val_and_train():
    if TRAIN_DATA_DIR.exists() and ID_VAL_OUT.exists():
        print("val + train data already prepared, skipping", flush=True)
        return
    ds = load_from_disk(ID_HQ_PATH)
    n = len(ds)
    rng = random.Random(SEED)
    idx = list(range(n))
    rng.shuffle(idx)
    val_idx = idx[:N_VAL]
    remaining_idx = idx[N_VAL:]

    if not ID_VAL_OUT.exists():
        val_texts = [ds[i]["text"] for i in val_idx]
        ID_VAL_OUT.parent.mkdir(parents=True, exist_ok=True)
        Dataset.from_dict({"text": val_texts}).save_to_disk(str(ID_VAL_OUT))
        print(f"wrote held-out val set: {len(val_texts)} docs -> {ID_VAL_OUT}", flush=True)

    if not TRAIN_DATA_DIR.exists():
        enc = get_encoding()
        rng2 = random.Random(SEED + 1)
        rng2.shuffle(remaining_idx)
        texts, total_tok = [], 0
        for i in remaining_idx:
            t = ds[i]["text"]
            tok_n = len(enc.encode(t, disallowed_special=()))
            texts.append(t)
            total_tok += tok_n
            if total_tok >= TARGET_TRAIN_TOKENS:
                break
        rng3 = random.Random(SEED + 2)
        rng3.shuffle(texts)
        TRAIN_DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
        Dataset.from_dict({"text": texts}).save_to_disk(str(TRAIN_DATA_DIR))
        print(f"wrote train subsample: {len(texts)} docs, ~{total_tok:,} tokens -> {TRAIN_DATA_DIR}", flush=True)

        # sanity check: zero overlap between train subsample and val set
        val_texts_set = set(load_from_disk(str(ID_VAL_OUT))["text"])
        train_texts_set = set(texts)
        overlap = val_texts_set & train_texts_set
        print(f"train/val overlap check: {len(overlap)} shared docs (expect 0)", flush=True)
        assert len(overlap) == 0, "train/val leakage detected in Indonesian reference split!"


def train_tokenizer():
    if (MODEL_OUT / "tokenizer.json").exists():
        print(f"tokenizer already trained at {MODEL_OUT}, skipping", flush=True)
        return
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run(
        [PY, "train_tokenizer.py",
         "--train_dirs", str(TRAIN_DATA_DIR),
         "--output_dir", str(MODEL_OUT),
         "--vocab_size", "32000",
         "--seed", str(SEED)],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    print(r.stdout[-3000:], flush=True)
    if r.returncode != 0:
        print(f"TOKENIZER TRAINING FAILED\n{r.stderr[-3000:]}", flush=True)
        sys.exit(1)
    print(f"tokenizer trained in {time.time()-t0:.0f}s -> {MODEL_OUT}", flush=True)


def train_model():
    t0 = time.time()
    r = subprocess.run(
        [PY, "train.py",
         "--tokenizer_path_or_id", str(MODEL_OUT),
         "--train_dirs", str(TRAIN_DATA_DIR),
         "--val_dirs", str(ID_VAL_OUT),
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
         "--run_name", "id_reference_10M"],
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
         "--data_dirs", str(ID_VAL_OUT),
         "--seq_len", "512",
         "--report_to", "none"],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    print(r.stdout[-3000:], flush=True)
    if r.returncode != 0:
        print(f"EVAL FAILED\n{r.stderr[-3000:]}", flush=True)
        return None
    ppl_path = REPO_ROOT / "eval" / "Indonesian-SmallLM-Reference10M" / "summary.json"
    if ppl_path.exists():
        ppl_data = json.loads(ppl_path.read_text())
        final = next((x for x in ppl_data if x.get("label") == "final"), ppl_data[0])
        return {"ppl": round(final["perplexity"], 3), "ppl_tokens": final["tokens"]}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "tokenizer", "train", "eval", "all"], default="all")
    args = ap.parse_args()

    if args.stage in ("prep", "all"):
        prepare_val_and_train()
    if args.stage in ("tokenizer", "all"):
        train_tokenizer()
    if args.stage in ("train", "all"):
        model_path, train_elapsed = train_model()
        if model_path is None:
            return
    if args.stage in ("eval", "all"):
        eval_result = eval_model()
        out = {
            "exp": "priority20_indonesian_reference",
            "created": datetime.now(timezone.utc).isoformat(),
            "config": {
                "target_train_tokens": TARGET_TRAIN_TOKENS, "n_epochs": N_EPOCHS, "seed": SEED,
                "arch": "llama, dim=768, n_layers=16, n_heads=12, vocab_size=32000 (train.py defaults)",
                "tokenizer": "freshly trained BPE, 32k vocab, on the Indonesian training subsample",
            },
            "eval": eval_result,
            "comparison": {
                "indonesian_reference_ppl": eval_result.get("ppl") if eval_result else None,
                "balinese_hq_only_10.9M_reference_ppl": BALINESE_REFERENCE_PPL,
            },
            "notes": (
                "Same-recipe Indonesian reference model at a token budget (~10.9M) "
                "matched to priority17's Balinese HQ-only-full result (PPL 28.682, "
                "5-seed mean). This is the most direct available apples-to-apples "
                "comparison for judging whether Balinese/Cirebonese PPL is 'on track' "
                "-- differs only in language/data richness, not architecture, "
                "tokenizer methodology, or eval protocol. Single seed (42), matching "
                "the ban_D/priority18 precedent for exploratory from-scratch runs."
            ),
        }
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
        print("PRIORITY20 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
