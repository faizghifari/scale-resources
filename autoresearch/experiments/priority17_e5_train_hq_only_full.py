"""Priority 17: Balinese "HQ-only, full local corpus" baseline -- per user's request
to contextualize the PPL differences seen across Arms A/B/D (all ~33-34 range,
differences of ~0.2-0.8 PPL). Those arms all share a deliberately-capped 15,000-doc
(807,631-token) HQ base, matched across arms for a fair synthetic-augmentation
comparison. This run answers a DIFFERENT question: what does PPL look like if the
model instead gets ALL locally available Balinese HQ text (196,404 docs, ~12.56M
tokens, dataset/cpt/bali_hq_no_val) and NO synthetic data at all? Establishes a
reference point for "how much headroom does more real data give vs. what synthetic
augmentation is currently buying us."

Same base checkpoint and recipe as every other arm this session (init from
models/Balinese-SmallLM-FilteredAll, seq_len=512, per_device_batch=2, grad_accum=8,
1 epoch, same 5-seed sweep for statistical parity with priority11/16's results). Val
set reused unchanged (exp/cache/e5_data/ban_val).

Writes:
  exp/cache/e5_data_hq_full/ban_hq_full/ (HF dataset)
  experiments/results/priority17_e5_hq_full_seed_sweep.json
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
DATA_OUT = CACHE_DIR / "e5_data_hq_full" / "ban_hq_full"
MODELS_OUT = REPO_ROOT / "autoresearch" / "exp" / "cache" / "e5_models_hq_full"
RESULTS_PATH = REPO_ROOT / "autoresearch" / "experiments" / "results" / "priority17_e5_hq_full_seed_sweep.json"
MMLU_PATH = REPO_ROOT / "autoresearch" / "exp" / "cache" / "bali_mmlu.json"

SEED = 42
SEEDS = [42, 123, 7, 2024, 99]

# fixed references from this session's completed runs, for the comparison table
REFERENCES = {
    "arm_D_hq_15k_capped_only_1seed": {"ppl": None, "mmlu": None, "note": "see eval/ban_D/summary.json if present"},
    "arm_A_old_undersized_pool": {"ppl_mean": 34.147, "mmlu_mean": 0.2280},
    "arm_A_filtered_pool": {"ppl_mean": 33.978, "mmlu_mean": 0.2471},
    "arm_B_random_exemplar": {"ppl_mean": 33.305, "mmlu_mean": 0.2505},
}


def get_encoding():
    try:
        return tiktoken.encoding_for_model("gpt-5-nano")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def prepare_data():
    if DATA_OUT.exists():
        print(f"data already prepared at {DATA_OUT}, skipping prep", flush=True)
        return
    hq = load_from_disk(HQ_FULL_PATH)
    texts = list(hq["text"])
    rng = random.Random(SEED + 2)
    rng.shuffle(texts)
    enc = get_encoding()
    sample_n = min(3000, len(texts))
    sample_idx = random.Random(SEED).sample(range(len(texts)), sample_n)
    sample_tok = sum(len(enc.encode(texts[i], disallowed_special=())) for i in sample_idx)
    est_total_tok = sample_tok / sample_n * len(texts)
    print(f"HQ-full corpus: {len(texts)} docs, sampled-avg-based est_total_tokens={est_total_tok:,.0f}", flush=True)
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict({"text": texts}).save_to_disk(str(DATA_OUT))
    print(f"wrote {DATA_OUT}", flush=True)


def load_status():
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {"exp": "priority17_e5_hq_full_seed_sweep",
            "config": {"lang": "balinese", "data": "bali_hq_no_val (full, no synthetic)", "seeds": SEEDS},
            "runs": {}}


def save_status(status):
    status["updated"] = datetime.now(timezone.utc).isoformat()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(status, indent=2, ensure_ascii=False))


def run(cmd, **kw):
    print(f"$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(f"FAILED rc={r.returncode}\nSTDOUT(tail):{r.stdout[-3000:]}\nSTDERR(tail):{r.stderr[-3000:]}", flush=True)
    return r


def train_eval_one(seed):
    model_name = f"ban_hq_full_seed{seed}"
    out_dir = MODELS_OUT / model_name
    t0 = time.time()
    r = run([PY, "train.py",
             "--tokenizer_path_or_id", BASE_CKPT,
             "--init_from_path_or_id", BASE_CKPT,
             "--train_dirs", str(DATA_OUT),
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
             "--seed", str(seed),
             "--dataloader_num_workers", "2",
             "--run_name", model_name])
    train_elapsed = time.time() - t0
    if r.returncode != 0:
        return None, train_elapsed, 0, 0

    t1 = time.time()
    r_ppl = run([PY, "eval_ppl.py",
                 "--model_path_or_id", str(out_dir),
                 "--data_dirs", str(VAL_DIR),
                 "--seq_len", "512",
                 "--report_to", "none"])
    ppl_elapsed = time.time() - t1
    if r_ppl.returncode != 0:
        return None, train_elapsed, ppl_elapsed, 0

    t2 = time.time()
    r_mcqa = run([PY, "eval_mcqa.py",
                  "--model_path_or_id", str(out_dir),
                  "--data_path", str(MMLU_PATH),
                  "--lang", "bali",
                  "--report_to", "none"])
    mcqa_elapsed = time.time() - t2
    if r_mcqa.returncode != 0:
        return None, train_elapsed, ppl_elapsed, mcqa_elapsed

    ppl_path = REPO_ROOT / "eval" / model_name / "summary.json"
    mcqa_path = REPO_ROOT / "eval_mcqa" / model_name / model_name / "summary.json"
    entry = {"seed": seed, "model_name": model_name,
              "train_elapsed_s": round(train_elapsed, 1),
              "ppl_eval_elapsed_s": round(ppl_elapsed, 1),
              "mcqa_eval_elapsed_s": round(mcqa_elapsed, 1)}
    if ppl_path.exists():
        ppl_data = json.loads(ppl_path.read_text())
        final = next((x for x in ppl_data if x.get("label") == "final"), ppl_data[0])
        entry["ppl"] = round(final["perplexity"], 3)
        entry["ppl_tokens"] = final["tokens"]
    if mcqa_path.exists():
        mcqa_data = json.loads(mcqa_path.read_text())
        entry["mmlu"] = round(mcqa_data["overall_accuracy"], 4)
        entry["mmlu_n"] = mcqa_data["total_questions"]

    if out_dir.exists():
        shutil.rmtree(out_dir)
        print(f"deleted checkpoint {out_dir} after extracting eval numbers", flush=True)

    return entry, train_elapsed, ppl_elapsed, mcqa_elapsed


def main():
    prepare_data()
    status = load_status()
    for seed in SEEDS:
        key = f"seed{seed}"
        existing = status["runs"].get(key)
        if existing and "ppl" in existing and "mmlu" in existing:
            print(f"[{key}] already done, skipping", flush=True)
            continue
        print(f"[{key}] starting train+eval (HQ-full, no synthetic)", flush=True)
        entry, t_train, t_ppl, t_mcqa = train_eval_one(seed)
        if entry is None:
            print(f"[{key}] FAILED, stopping run", flush=True)
            status["runs"][key] = {"seed": seed, "failed": True}
            save_status(status)
            return
        status["runs"][key] = entry
        save_status(status)
        print(f"[{key}] DONE ppl={entry.get('ppl')} mmlu={entry.get('mmlu')} "
              f"(train={t_train:.0f}s ppl_eval={t_ppl:.0f}s mcqa_eval={t_mcqa:.0f}s)", flush=True)

    ppl_vals = [status["runs"][f"seed{s}"]["ppl"] for s in SEEDS if f"seed{s}" in status["runs"] and "ppl" in status["runs"][f"seed{s}"]]
    mmlu_vals = [status["runs"][f"seed{s}"]["mmlu"] for s in SEEDS if f"seed{s}" in status["runs"] and "mmlu" in status["runs"][f"seed{s}"]]
    if ppl_vals:
        status["summary"] = {
            "n_seeds": len(ppl_vals),
            "ppl_mean": round(sum(ppl_vals) / len(ppl_vals), 3),
            "ppl_min": round(min(ppl_vals), 3), "ppl_max": round(max(ppl_vals), 3),
            "mmlu_mean": round(sum(mmlu_vals) / len(mmlu_vals), 4),
            "mmlu_min": round(min(mmlu_vals), 4), "mmlu_max": round(max(mmlu_vals), 4),
        }
        status["comparison_references"] = REFERENCES
    save_status(status)
    print("ALL RUNS COMPLETE", flush=True)
    print(json.dumps(status.get("summary", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()
