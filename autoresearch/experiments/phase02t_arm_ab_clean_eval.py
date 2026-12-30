"""Phase 02t: re-settle Arm A vs Arm B on the CLEAN v6 eval set.

THE QUESTION
------------
priority11/16 found Arm B (random exemplar) beats Arm A (SAE-gap-guided), 5 seeds
each, ranges not overlapping:

    Arm B          ppl 33.305  [33.061, 33.508]
    Arm A filtered ppl 33.978  [33.771, 34.114]
    seed sd ~0.13, so the 0.673 gap is ~5 sigma

That is the single number deciding whether to spend ~$43 regenerating both arms on
hosted gpt-oss-120b. But it was measured against exp/cache/e5_data/ban_val, and an
audit of that val set this run found:

    old_val (300 docs)   s_ban 0.393   25.7% of docs fail the v6 quality gauntlet
                                       (18.7% below the Balinese lexicon floor,
                                        5.7% Kaskus slang, 2.3% Indonesian-dominant)
    v6_val  (6,890 docs) s_ban 0.626   0.0% fail (it was built with that gauntlet)

So the published arm numbers are perplexity against a target that is a quarter
junk, on a 300-document sample. This re-runs the identical recipe and changes only
what is being measured against.

WHAT THIS RUN CONTROLS FOR
--------------------------
The arms were also audited for the obvious confound -- that Arm A might simply be
dirtier and lose for that reason rather than because of the gap mechanism. They
are not: Arm A 18.1% would-fail / s_ban 0.449, Arm B 18.8% / s_ban 0.455. Matched.
So whatever ordering survives on clean data is about the mechanism.

RECIPE: UNCHANGED FROM priority11/16
CPT from models/Balinese-SmallLM-FilteredAll, seq_len 512, per_device_batch 2,
grad_accum 8, 1 epoch. Only --train_dirs and --seed vary. Keeping the recipe fixed
is what makes the old-val column a genuine continuity check: if this run does not
reproduce ~33.3 / ~34.0 on old_val, the harness changed and the v6 column cannot be
trusted either.

These are CPT runs, not from-scratch. Each arm corpus is only ~1.2M tokens, far too
little to train from scratch, which is why the original design used a base
checkpoint. Consequence to remember when reading the numbers: they are NOT
comparable to the phase02o mixing curve, which is from-scratch on a different
tokenizer. bits_per_byte is reported precisely because it is the one
tokenizer-agnostic quantity that can cross that boundary.

MMLU is reported for every run. It has never moved off chance (0.227-0.259 on
4-way) and should not be treated as an outcome measure, but the numbers are
recorded rather than dropped.

Writes: experiments/results/phase02t_arm_ab_clean_eval.json
"""
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path("/home/haznitrama/scale-resources")
PY = str(REPO_ROOT / ".venv" / "bin" / "python")
BASE_CKPT = str(REPO_ROOT / "models" / "Balinese-SmallLM-FilteredAll")
MODELS_OUT = REPO_ROOT / "autoresearch" / "exp" / "cache" / "e5_models_phase02t"
RESULTS_PATH = REPO_ROOT / "autoresearch" / "experiments" / "results" / "phase02t_arm_ab_clean_eval.json"
MMLU_PATH = REPO_ROOT / "autoresearch" / "exp" / "cache" / "bali_mmlu.json"

ARMS = {
    "A_filtered": REPO_ROOT / "dataset/arms/a/ban/pilot/filtered",
    "B":          REPO_ROOT / "dataset/arms/b/ban/pilot/1m",
}
VAL_SETS = {
    "old_val": REPO_ROOT / "autoresearch/exp/cache/e5_data/ban_val",
    "v6_val":  REPO_ROOT / "dataset/cpt/ban_clean_v6_val",
}
SEEDS = [42, 123, 7, 2024, 99]

PUBLISHED = {  # what priority11/16 reported on old_val, for the continuity check
    "A_filtered": {"ppl_mean": 33.978, "ppl_min": 33.771, "ppl_max": 34.114},
    "B":          {"ppl_mean": 33.305, "ppl_min": 33.061, "ppl_max": 33.508},
}

_val_bytes = {}


def val_bytes(name):
    """UTF-8 byte count of a val set, for bits-per-byte."""
    if name not in _val_bytes:
        from datasets import load_from_disk
        texts = load_from_disk(str(VAL_SETS[name]))["text"]
        _val_bytes[name] = sum(len(t.encode("utf-8")) for t in texts)
    return _val_bytes[name]


def bits_per_byte(avg_nll, n_tokens, name):
    """avg_nll is nats/token. Total nats / total bytes / ln2 = bits per byte --
    the only quantity comparable across different tokenizers."""
    if avg_nll is None or not n_tokens:
        return None
    return round(avg_nll * n_tokens / (val_bytes(name) * math.log(2)), 4)


def load_status():
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {
        "exp": "phase02t_arm_ab_clean_eval",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"arms": {k: str(v) for k, v in ARMS.items()},
                   "val_sets": {k: str(v) for k, v in VAL_SETS.items()},
                   "seeds": SEEDS, "base_ckpt": BASE_CKPT,
                   "recipe": "identical to priority11/16 (CPT, seq_len 512, bs2, ga8, 1 epoch)"},
        "val_audit": {
            "old_val": "300 docs, s_ban 0.393, 25.7% fail the v6 quality gauntlet",
            "v6_val": "6,890 docs, s_ban 0.626, 0.0% fail (built with that gauntlet)",
        },
        "arm_audit": {
            "note": "arms matched on cleanliness, so ordering is not a data-quality artifact",
            "A_filtered": "18.1% would-fail, s_ban 0.449",
            "B": "18.8% would-fail, s_ban 0.455",
        },
        "runs": {},
    }


def save_status(s):
    s["updated"] = datetime.now(timezone.utc).isoformat()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(s, indent=2, ensure_ascii=False))


def run(cmd):
    r = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAILED rc={r.returncode}\nSTDOUT:{r.stdout[-2500:]}\nSTDERR:{r.stderr[-2500:]}", flush=True)
    return r


def read_ppl_summary(model_name):
    p = REPO_ROOT / "eval" / model_name / "summary.json"
    if not p.exists():
        return None, None
    data = json.loads(p.read_text())
    final = next((x for x in data if x.get("label") == "final"), data[0])
    return final.get("perplexity"), final


def train_eval_one(arm, seed):
    model_name = f"ban_{arm}_p02t_seed{seed}"
    out_dir = MODELS_OUT / model_name
    entry = {"arm": arm, "seed": seed, "model_name": model_name}

    t0 = time.time()
    r = run([PY, "train.py",
             "--tokenizer_path_or_id", BASE_CKPT,
             "--init_from_path_or_id", BASE_CKPT,
             "--train_dirs", str(ARMS[arm]),
             "--val_dirs", str(VAL_SETS["old_val"]),
             "--output_dir", str(out_dir),
             "--seq_len", "512",
             "--num_train_epochs", "1",
             "--per_device_train_batch_size", "2",
             "--per_device_eval_batch_size", "2",
             "--gradient_accumulation_steps", "8",
             "--save_strategy", "epoch", "--eval_strategy", "epoch",
             "--disable_early_stopping", "--report_to", "none",
             "--seed", str(seed),
             "--dataloader_num_workers", "2",
             "--run_name", model_name])
    entry["train_elapsed_s"] = round(time.time() - t0, 1)
    if r.returncode != 0:
        entry["failed"] = "train"
        return entry

    # eval_ppl writes to eval/<model_name>/summary.json and has no output-dir flag,
    # so each val set must be read back before the next call overwrites it
    for vname in VAL_SETS:
        rp = run([PY, "eval_ppl.py",
                  "--model_path_or_id", str(out_dir),
                  "--data_dirs", str(VAL_SETS[vname]),
                  "--seq_len", "512", "--report_to", "none"])
        if rp.returncode != 0:
            entry[f"ppl_{vname}"] = None
            continue
        ppl, final = read_ppl_summary(model_name)
        entry[f"ppl_{vname}"] = round(ppl, 3) if ppl else None
        if final:
            entry[f"tokens_{vname}"] = final.get("tokens")
            entry[f"bpb_{vname}"] = bits_per_byte(final.get("avg_nll"), final.get("tokens"), vname)

    rm = run([PY, "eval_mcqa.py", "--model_path_or_id", str(out_dir),
              "--data_path", str(MMLU_PATH), "--lang", "bali", "--report_to", "none"])
    if rm.returncode == 0:
        mp = REPO_ROOT / "eval_mcqa" / model_name / model_name / "summary.json"
        if mp.exists():
            md = json.loads(mp.read_text())
            entry["mmlu"] = round(md["overall_accuracy"], 4)
            entry["mmlu_n"] = md["total_questions"]

    if out_dir.exists():
        shutil.rmtree(out_dir)
    return entry


def summarise(status):
    import numpy as np
    from scipy.stats import ttest_ind, mannwhitneyu
    out = {}
    for vname in VAL_SETS:
        per_arm = {}
        for arm in ARMS:
            vals = [e[f"ppl_{vname}"] for e in status["runs"].values()
                    if e.get("arm") == arm and e.get(f"ppl_{vname}")]
            bpbs = [e.get(f"bpb_{vname}") for e in status["runs"].values()
                    if e.get("arm") == arm and e.get(f"bpb_{vname}")]
            if vals:
                per_arm[arm] = {
                    "n_seeds": len(vals),
                    "ppl_mean": round(float(np.mean(vals)), 3),
                    "ppl_sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None,
                    "ppl_min": round(min(vals), 3), "ppl_max": round(max(vals), 3),
                    "bpb_mean": round(float(np.mean(bpbs)), 4) if bpbs else None,
                }
        entry = {"per_arm": per_arm}
        a = [e[f"ppl_{vname}"] for e in status["runs"].values()
             if e.get("arm") == "A_filtered" and e.get(f"ppl_{vname}")]
        b = [e[f"ppl_{vname}"] for e in status["runs"].values()
             if e.get("arm") == "B" and e.get(f"ppl_{vname}")]
        if len(a) > 1 and len(b) > 1:
            t, p = ttest_ind(a, b, equal_var=False)
            u, pu = mannwhitneyu(a, b, alternative="two-sided")
            pooled = float(np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)) or 1e-9
            entry["A_vs_B"] = {
                "diff_A_minus_B": round(float(np.mean(a) - np.mean(b)), 4),
                "welch_t": round(float(t), 3), "welch_p": float(p),
                "mannwhitney_p": float(pu),
                "cohens_d": round(float((np.mean(a) - np.mean(b)) / pooled), 3),
                "ranges_overlap": not (max(a) < min(b) or max(b) < min(a)),
                "winner": "B" if np.mean(b) < np.mean(a) else "A",
            }
        out[vname] = entry

    mm = {}
    for arm in ARMS:
        vals = [e["mmlu"] for e in status["runs"].values()
                if e.get("arm") == arm and e.get("mmlu") is not None]
        if vals:
            mm[arm] = {"n": len(vals), "mean": round(float(np.mean(vals)), 4),
                       "min": round(min(vals), 4), "max": round(max(vals), 4),
                       "chance_4way": 0.25}
    out["mmlu"] = mm
    return out


def main():
    status = load_status()
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}_seed{seed}"
            if key in status["runs"] and "ppl_v6_val" in status["runs"][key]:
                print(f"[{key}] done, skip", flush=True)
                continue
            print(f"[{key}] train+eval", flush=True)
            e = train_eval_one(arm, seed)
            status["runs"][key] = e
            save_status(status)
            print(f"[{key}] old_val={e.get('ppl_old_val')} v6_val={e.get('ppl_v6_val')} "
                  f"bpb_v6={e.get('bpb_v6_val')} mmlu={e.get('mmlu')} "
                  f"({e.get('train_elapsed_s')}s)", flush=True)

    status["summary"] = summarise(status)
    status["continuity_check"] = {
        "published_on_old_val": PUBLISHED,
        "note": ("If this run's old_val means land near the published values, the "
                 "harness is unchanged and the v6_val column is trustworthy."),
    }
    save_status(status)
    print(json.dumps(status["summary"], indent=2), flush=True)
    print("PHASE02T COMPLETE", flush=True)


if __name__ == "__main__":
    main()
