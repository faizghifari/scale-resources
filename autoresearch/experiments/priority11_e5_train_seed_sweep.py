"""Priority 11 (task #8, this run): CPT retrain + PPL/MCQA eval for Balinese Arms A/B
at the new ~1M-token/arm scale (priority10's data), across 5 seeds -- per user's
direction to scale to 1M tokens, and per this project's own standing recommendation
(report.md Section 7 / priority4b's 2-seed check) that a single seed is not trustworthy,
which matters more now that synthetic data is ~56-60% of the training mix (vs 5.6% at
400 docs/arm) instead of a small perturbation on top of a dominant HQ base.

Recipe is IDENTICAL to exp/e5_run_cpt.sh (the frozen original recipe): train.py
--init_from_path_or_id models/Balinese-SmallLM-FilteredAll, seq_len=512,
per_device_train_batch_size=2, gradient_accumulation_steps=8, 1 epoch, save/eval
strategy=epoch. Only --train_dirs (new e5_data_1m paths), --seed, and --output_dir
vary per run.

Disk-safety practice (same as priority4/4b): each checkpoint is deleted immediately
after its eval numbers are extracted -- do NOT let 10 x ~11GB checkpoints accumulate.

Resumable: skips any (arm, seed) already recorded in the status JSON with both ppl and
mmlu present.

Writes (updated after every (arm, seed) completes):
  experiments/results/priority11_e5_1m_seed_sweep.json

Usage (long-running, run detached):
  nohup .venv/bin/python autoresearch/experiments/priority11_e5_train_seed_sweep.py \
    > autoresearch/experiments/priority11_e5_train_seed_sweep.log 2>&1 & disown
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
DATA_DIR = REPO_ROOT / "autoresearch" / "exp" / "cache" / "e5_data_1m"
VAL_DIR = REPO_ROOT / "autoresearch" / "exp" / "cache" / "e5_data" / "ban_val"
MODELS_OUT = REPO_ROOT / "autoresearch" / "exp" / "cache" / "e5_models_1m"
RESULTS_PATH = REPO_ROOT / "autoresearch" / "experiments" / "results" / "priority11_e5_1m_seed_sweep.json"
MMLU_PATH = REPO_ROOT / "autoresearch" / "exp" / "cache" / "bali_mmlu.json"

ARMS = ["A", "B"]
SEEDS = [42, 123, 7, 2024, 99]


def load_status():
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {"exp": "priority11_e5_1m_seed_sweep", "config": {"lang": "balinese", "arms": ARMS, "seeds": SEEDS},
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


def train_eval_one(arm, seed):
    model_name = f"ban_{arm}_1m_seed{seed}"
    out_dir = MODELS_OUT / model_name
    t0 = time.time()

    r = run([PY, "train.py",
             "--tokenizer_path_or_id", BASE_CKPT,
             "--init_from_path_or_id", BASE_CKPT,
             "--train_dirs", str(DATA_DIR / f"ban_{arm}_1m"),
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
    entry = {"arm": arm, "seed": seed, "model_name": model_name,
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

    # disk-safety: delete checkpoint immediately after extracting eval numbers
    if out_dir.exists():
        shutil.rmtree(out_dir)
        print(f"deleted checkpoint {out_dir} after extracting eval numbers", flush=True)

    return entry, train_elapsed, ppl_elapsed, mcqa_elapsed


def main():
    status = load_status()
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}_seed{seed}"
            existing = status["runs"].get(key)
            if existing and "ppl" in existing and "mmlu" in existing:
                print(f"[{key}] already done, skipping", flush=True)
                continue
            print(f"[{key}] starting train+eval ({DATA_DIR / f'ban_{arm}_1m'})", flush=True)
            entry, t_train, t_ppl, t_mcqa = train_eval_one(arm, seed)
            if entry is None:
                print(f"[{key}] FAILED (train={t_train:.0f}s ppl={t_ppl:.0f}s mcqa={t_mcqa:.0f}s), stopping run", flush=True)
                status["runs"][key] = {"arm": arm, "seed": seed, "failed": True}
                save_status(status)
                return
            status["runs"][key] = entry
            save_status(status)
            print(f"[{key}] DONE ppl={entry.get('ppl')} mmlu={entry.get('mmlu')} "
                  f"(train={t_train:.0f}s ppl_eval={t_ppl:.0f}s mcqa_eval={t_mcqa:.0f}s)", flush=True)

    # summarize
    for arm in ARMS:
        ppl_vals = [status["runs"][f"{arm}_seed{s}"]["ppl"] for s in SEEDS if f"{arm}_seed{s}" in status["runs"] and "ppl" in status["runs"][f"{arm}_seed{s}"]]
        mmlu_vals = [status["runs"][f"{arm}_seed{s}"]["mmlu"] for s in SEEDS if f"{arm}_seed{s}" in status["runs"] and "mmlu" in status["runs"][f"{arm}_seed{s}"]]
        if ppl_vals:
            status.setdefault("summary", {})[arm] = {
                "n_seeds": len(ppl_vals),
                "ppl_mean": round(sum(ppl_vals) / len(ppl_vals), 3),
                "ppl_min": round(min(ppl_vals), 3), "ppl_max": round(max(ppl_vals), 3),
                "mmlu_mean": round(sum(mmlu_vals) / len(mmlu_vals), 4),
                "mmlu_min": round(min(mmlu_vals), 4), "mmlu_max": round(max(mmlu_vals), 4),
            }
    save_status(status)
    print("ALL RUNS COMPLETE", flush=True)
    print(json.dumps(status.get("summary", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()
