"""Priority 16: CPT retrain + PPL/MCQA eval for Balinese Arm A, regenerated from the
diversity-filtered full-scale exemplar pool (priority14/15), across the SAME 5 seeds
priority11 used for Arm B -- closing the loop on the seed-sweep finding. Identical
recipe to priority11_e5_train_seed_sweep.py (same as exp/e5_run_cpt.sh): train.py
--init_from_path_or_id models/Balinese-SmallLM-FilteredAll, seq_len=512,
per_device_batch=2, grad_accum=8, 1 epoch, save/eval strategy=epoch. Only
--train_dirs, --seed, --output_dir vary.

Same disk-safety practice: each checkpoint deleted immediately after extracting eval
numbers.

Writes (updated after every seed completes):
  experiments/results/priority16_e5_filtered_seed_sweep.json

Usage (run detached):
  nohup .venv/bin/python autoresearch/experiments/priority16_train_seed_sweep_filtered.py \
    > autoresearch/experiments/priority16_train_seed_sweep_filtered.log 2>&1 & disown
"""
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path("/home/haznitrama/scale-resources")
PY = str(REPO_ROOT / ".venv" / "bin" / "python")
BASE_CKPT = str(REPO_ROOT / "models" / "Balinese-SmallLM-FilteredAll")
DATA_DIR = REPO_ROOT / "autoresearch" / "exp" / "cache" / "e5_data_filtered"
VAL_DIR = REPO_ROOT / "autoresearch" / "exp" / "cache" / "e5_data" / "ban_val"
MODELS_OUT = REPO_ROOT / "autoresearch" / "exp" / "cache" / "e5_models_filtered"
RESULTS_PATH = REPO_ROOT / "autoresearch" / "experiments" / "results" / "priority16_e5_filtered_seed_sweep.json"
MMLU_PATH = REPO_ROOT / "autoresearch" / "exp" / "cache" / "bali_mmlu.json"

SEEDS = [42, 123, 7, 2024, 99]
# priority11's Arm B result (fixed reference for comparison, already complete)
ARM_B_REFERENCE = {
    "ppl_mean": 33.305, "ppl_min": 33.061, "ppl_max": 33.508,
    "mmlu_mean": 0.2505, "mmlu_min": 0.2293, "mmlu_max": 0.2845,
    "n_seeds": 5,
}
# priority11's OLD Arm A result (undersized-pool, fixed reference)
ARM_A_OLD_REFERENCE = {
    "ppl_mean": 34.147, "ppl_min": 34.044, "ppl_max": 34.352,
    "mmlu_mean": 0.228, "mmlu_min": 0.2229, "mmlu_max": 0.2335,
    "n_seeds": 5,
}


def load_status():
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {"exp": "priority16_e5_filtered_seed_sweep",
            "config": {"lang": "balinese", "arm": "A_filtered", "seeds": SEEDS},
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
    model_name = f"ban_A_filtered_seed{seed}"
    out_dir = MODELS_OUT / model_name
    t0 = time.time()

    r = run([PY, "train.py",
             "--tokenizer_path_or_id", BASE_CKPT,
             "--init_from_path_or_id", BASE_CKPT,
             "--train_dirs", str(DATA_DIR / "ban_A_filtered"),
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
    status = load_status()
    for seed in SEEDS:
        key = f"seed{seed}"
        existing = status["runs"].get(key)
        if existing and "ppl" in existing and "mmlu" in existing:
            print(f"[{key}] already done, skipping", flush=True)
            continue
        print(f"[{key}] starting train+eval", flush=True)
        entry, t_train, t_ppl, t_mcqa = train_eval_one(seed)
        if entry is None:
            print(f"[{key}] FAILED (train={t_train:.0f}s ppl={t_ppl:.0f}s mcqa={t_mcqa:.0f}s), stopping run", flush=True)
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
        status["comparison"] = {
            "arm_a_filtered_this_run": status["summary"],
            "arm_a_old_undersized_pool_reference": ARM_A_OLD_REFERENCE,
            "arm_b_reference": ARM_B_REFERENCE,
        }
    save_status(status)
    print("ALL RUNS COMPLETE", flush=True)
    print(json.dumps(status.get("comparison", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()
