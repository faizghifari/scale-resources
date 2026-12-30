"""Phase 11: does the Arm A vs Arm B verdict survive an out-of-distribution eval?

WHY THIS IS NOT SETTLED AFTER ALL
---------------------------------
phase02t declared Arm A a settled negative: 5 seeds per arm, Arm A 33.090 +/-0.201
against Arm B 32.130 +/-0.040, Cohen d=6.61, non-overlapping ranges, confirmed in
bits-per-byte. That result is real, but it was measured ENTIRELY on
ban_clean_v6_val -- a random split of the same pooled sources as training.

phase10 then showed what that eval is worth. It ranks real_only_16x as the best
model in the programme (in-distribution 18.7) when the same checkpoint is nearly
the worst thing we have on unseen Balinese (1371.5, a 73x generalisation gap).
Every conclusion resting on that eval alone has to be re-checked, and the Arm A
verdict is one of them.

There is a specific reason to expect a flip rather than a confirmation. The
mixture's out-of-distribution advantage comes from TOPICAL BREADTH beyond the
Wikisource-heavy real corpus (phase03b: Arm C sits at AUC 0.9999 from real
Balinese; phase06: zero verbatim 10-gram overlap). Arm A was steered toward
Indonesian-typical topics -- which is a source of exactly that breadth. So Arm A
may show the same dissociation real_only_4x and mix_300M_real4x do: worse
in-distribution, better on text it never saw. Or its topics may be the wrong
ones and it loses on both, which would make the original verdict stronger rather
than weaker. Both outcomes are worth the 40 minutes.

WHAT IS HELD FIXED
------------------
Recipe identical to phase02t, which was itself identical to priority11/16: CPT
from models/Balinese-SmallLM-FilteredAll, seq_len 512, bs2, ga8, 1 epoch, same
five seeds. The ONLY addition is out-of-distribution scoring before the
checkpoint is deleted -- phase02t discarded each model after eval, which is why
this cannot be a re-score and has to be a re-run.

MMLU is dropped. It sat at 0.227-0.259 against 4-way chance 0.25 across the
entire programme; it measures nothing here and costs time.

NOTE ON TOKENIZERS: the base checkpoint uses a 32k vocab, not the v6 ban_16k
used everywhere else, so OOD perplexities here are NOT comparable to phase10's
numbers. They are only comparable to each other, which is all the A-vs-B
question needs.

Writes: experiments/results/phase11_armab_ood.json
"""
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))

PY = str(ROOT / ".venv" / "bin" / "python")
BASE_CKPT = str(ROOT / "models" / "Balinese-SmallLM-FilteredAll")
MODELS_OUT = ROOT / "autoresearch/exp/cache/phase11_models"
RESULTS = ROOT / "autoresearch/experiments/results/phase11_armab_ood.json"
OOD_SET = ROOT / "dataset/eval/ban_nusax_test_clean"
IND_VAL = ROOT / "dataset/cpt/ban_clean_v6_val"

ARMS = {
    "A_filtered": ROOT / "dataset/arms/a/ban/pilot/filtered",
    "B":          ROOT / "dataset/arms/b/ban/pilot/1m",
}
SEEDS = [42, 123, 7, 2024, 99]

PHASE02T_INDIST = {  # what the in-distribution eval said, for the comparison
    "A_filtered": {"ppl_mean": 33.090, "sd": 0.201},
    "B":          {"ppl_mean": 32.130, "sd": 0.040},
}


def score_set(model_dir, tok, texts):
    from phase10_ood_scoring import score as ood_score
    from transformers import AutoModelForCausalLM
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = AutoModelForCausalLM.from_pretrained(str(model_dir)).to(dev).eval()
    nll, n = ood_score(m, tok, texts, device=dev)
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
    return math.exp(nll), n


def main():
    from datasets import load_from_disk
    from transformers import AutoTokenizer

    if not OOD_SET.exists():
        print(f"missing {OOD_SET}; run phase08c first", flush=True)
        sys.exit(1)
    tok = AutoTokenizer.from_pretrained(BASE_CKPT)
    ood_texts = list(load_from_disk(str(OOD_SET))["text"])
    ind_texts = list(load_from_disk(str(IND_VAL))["text"])[:400]
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {
        "exp": "phase11_armab_ood",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("phase02t settled Arm A as a negative using ban_clean_v6_val alone. "
                     "phase10 showed that eval ranks the most-memorised checkpoint best. "
                     "Does the verdict survive out of distribution?"),
        "phase02t_indistribution": PHASE02T_INDIST,
        "tokenizer_note": ("base checkpoint is 32k vocab, not v6 ban_16k, so these OOD "
                           "perplexities are comparable to each other but NOT to phase10"),
        "runs": {},
    }

    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}__s{seed}"
            if key in res["runs"] and "ood_ppl" in res["runs"][key]:
                print(f"[{key}] done", flush=True)
                continue
            out_dir = MODELS_OUT / key
            print(f"=== {key} ===", flush=True)
            t0 = time.time()
            r = subprocess.run(
                [PY, "train.py",
                 "--tokenizer_path_or_id", BASE_CKPT,
                 "--init_from_path_or_id", BASE_CKPT,
                 "--train_dirs", str(ARMS[arm]),
                 "--val_dirs", str(IND_VAL),
                 "--output_dir", str(out_dir),
                 "--seq_len", "512", "--num_train_epochs", "1",
                 "--per_device_train_batch_size", "2",
                 "--per_device_eval_batch_size", "2",
                 "--gradient_accumulation_steps", "8",
                 "--save_strategy", "epoch", "--eval_strategy", "epoch",
                 "--disable_early_stopping", "--report_to", "none",
                 "--seed", str(seed), "--dataloader_num_workers", "2",
                 "--run_name", key],
                cwd=str(ROOT), capture_output=True, text=True)
            if r.returncode != 0:
                res["runs"][key] = {"failed": "train",
                                    "stderr": r.stderr[-1500:]}
                RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
                print(f"  FAILED rc={r.returncode}", flush=True)
                continue
            secs = round(time.time() - t0, 1)
            ood, n_o = score_set(out_dir, tok, ood_texts)
            ind, n_i = score_set(out_dir, tok, ind_texts)
            res["runs"][key] = {
                "arm": arm, "seed": seed, "train_seconds": secs,
                "ood_ppl": round(ood, 2), "ood_tokens": n_o,
                "indist_ppl": round(ind, 2), "indist_tokens": n_i,
                "ood_over_indist": round(ood / ind, 2),
            }
            RESULTS.parent.mkdir(parents=True, exist_ok=True)
            RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
            print(f"  OOD {ood:.1f}  in-dist {ind:.1f}  ratio {ood/ind:.2f}", flush=True)
            shutil.rmtree(out_dir, ignore_errors=True)

    # ---- verdict ----
    by_arm = {}
    for k, v in res["runs"].items():
        if "ood_ppl" in v:
            by_arm.setdefault(v["arm"], []).append(v)
    summary = {}
    for arm, rows in by_arm.items():
        o = [r["ood_ppl"] for r in rows]
        i = [r["indist_ppl"] for r in rows]
        summary[arm] = {
            "n": len(rows),
            "ood_mean": round(statistics.mean(o), 2),
            "ood_sd": round(statistics.stdev(o), 3) if len(o) > 1 else None,
            "ood_range": [min(o), max(o)],
            "indist_mean": round(statistics.mean(i), 2),
            "indist_sd": round(statistics.stdev(i), 3) if len(i) > 1 else None,
        }
    res["summary"] = summary
    if {"A_filtered", "B"} <= set(summary):
        a, b = summary["A_filtered"], summary["B"]
        d_ood = a["ood_mean"] - b["ood_mean"]
        spread = max([s for s in (a["ood_sd"], b["ood_sd"]) if s] or [0.0])
        res["verdict"] = {
            "ood_diff_A_minus_B": round(d_ood, 2),
            "pooled_sd": round(spread, 3),
            "winner_ood": "B" if d_ood > 0 else "A_filtered",
            "winner_indistribution_phase02t": "B",
            "flipped": bool(d_ood < 0),
            "reading": ("A wins out of distribution while losing in-distribution -- the "
                        "same dissociation the mixtures show, and the phase02t verdict "
                        "was an artifact of the eval"
                        if d_ood < 0 else
                        "B wins on BOTH evals, so the phase02t verdict stands and is "
                        "strengthened rather than overturned"),
        }
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\n{'arm':14s}{'n':>3s}{'OOD mean':>11s}{'OOD sd':>9s}{'in-dist':>10s}")
    for arm, s in summary.items():
        print(f"{arm:14s}{s['n']:>3d}{s['ood_mean']:>11.2f}"
              f"{(s['ood_sd'] or 0):>9.3f}{s['indist_mean']:>10.2f}")
    if "verdict" in res:
        print(f"\nVERDICT: {res['verdict']['reading']}")
    print("PHASE11 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
