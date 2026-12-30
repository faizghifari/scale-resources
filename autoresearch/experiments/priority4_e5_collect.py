"""Priority 4 (this run's addition): collect E5 downstream results for Balinese after
scaling up Arms A/B (400 docs/arm, this run's Priority-2 generation). Arms C and D are
UNCHANGED by this run (C's synthetic data untouched; D has no synthetic component),
so their numbers are reused directly from the existing, un-modified
eval/ban_{C,D}/summary.json + eval_mcqa/ban_{C,D}/ban_{C,D}/summary.json (the same
files ralph/results/e5_ban.json's original numbers came from) rather than retrained.

Writes: autoresearch/experiments/results/e5_ban_rerun.json
(does NOT touch ralph/results/e5_ban.json, which still reflects the original,
pilot-scale, frozen result reported in report.md Section 5.6)
"""
import json
from pathlib import Path
from datetime import datetime, timezone

REPO_ROOT = Path("/home/haznitrama/scale-resources")
RESULTS_OUT = REPO_ROOT / "autoresearch" / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)

# arm -> (ppl_model_name, mcqa_model_name) : C/D reuse the ORIGINAL, untouched eval dirs;
# A/B point at this run's new *_rerun eval dirs.
ARM_MODEL_NAMES = {
    "D": "ban_D",
    "A": "ban_A_rerun",
    "B": "ban_B_rerun",
    "C": "ban_C",
}


def main():
    metrics = {}
    for arm, model_name in ARM_MODEL_NAMES.items():
        ppl_path = REPO_ROOT / "eval" / model_name / "summary.json"
        mcqa_path = REPO_ROOT / "eval_mcqa" / model_name / model_name / "summary.json"
        entry = {}
        if ppl_path.exists():
            ppl_data = json.loads(ppl_path.read_text())
            final = next((r for r in ppl_data if r.get("label") == "final"), ppl_data[0])
            entry["ppl"] = round(final["perplexity"], 3)
            entry["ppl_tokens"] = final["tokens"]
        else:
            print(f"WARNING: missing {ppl_path}")
        if mcqa_path.exists():
            mcqa_data = json.loads(mcqa_path.read_text())
            entry["mmlu"] = round(mcqa_data["overall_accuracy"], 4)
            entry["mmlu_n"] = mcqa_data["total_questions"]
        else:
            print(f"WARNING: missing {mcqa_path}")
        entry["reused_unchanged_from_original_run"] = arm in ("C", "D")
        metrics[arm] = entry
        print(f"arm {arm} ({model_name}): {entry}")

    prep_path = RESULTS_OUT / "e5_data_prep_ban_rerun.json"
    token_budget = None
    if prep_path.exists():
        prep = json.loads(prep_path.read_text())
        token_budget = prep["e5_prep_ban_rerun"].get("hq_tokens")

    out = {
        "exp": "priority4_e5_rerun",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"lang": "balinese", "arms": list(ARM_MODEL_NAMES), "n_seeds": 1,
                    "scale": "Arms A/B at 400 docs/arm (100 pilot + 300 new, this run); C/D unchanged from original pilot-scale run"},
        "e5_ban_rerun": metrics,
        "e5": {"token_budget": token_budget, "n_seeds": 1},
        "notes": (
            "E5 downstream CPT results for Balinese after this run's Priority-2/3/4 "
            "scale-up. Arms A and B were RETRAINED this run (new CPT from "
            "models/Balinese-SmallLM-FilteredAll, 1 epoch, same recipe/hyperparameters "
            "as the original run: per_device_batch=2, grad_accum=8, seq_len=512, "
            "seed=42) on HQ(15000 docs)+400 passing synthetic docs/arm (vs. the "
            "original run's 93/94 docs/arm). Both trained checkpoints were deleted "
            "immediately after extracting these eval numbers, per disk-safety "
            "constraints (peak disk usage during training: ~24GB free of 26GB "
            "starting headroom, restored to 26GB after each deletion). Arms C and D "
            "are UNCHANGED by this run (C's synthetic data was not touched, D has no "
            "synthetic component at all) so their numbers here are the exact same "
            "eval/ban_{C,D} files backing the original ralph/results/e5_ban.json, not "
            "retrained a second time."
        ),
    }
    out_path = RESULTS_OUT / "e5_ban_rerun.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
