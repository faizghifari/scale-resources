"""E5 -- collect PPL + MCQA results across arms into a single results JSON.

Usage: .venv/bin/python exp/e5_collect_results.py --lang balinese --arms D,A,B,C
Writes: ralph/results/e5_<lang_code>.json
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import RESULTS_DIR

REPO_ROOT = Path("/home/haznitrama/scale-resources")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["balinese", "cirebonese"])
    ap.add_argument("--arms", default="D,A,B,C")
    args = ap.parse_args()
    lang_code = "ban" if args.lang == "balinese" else "cbn"
    arms = args.arms.split(",")

    metrics = {}
    for arm in arms:
        model_name = f"{lang_code}_{arm}"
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
        metrics[arm] = entry
        print(f"arm {arm}: {entry}")

    prep_path = RESULTS_DIR / f"e5_data_prep_{lang_code}.json"
    token_budget = None
    if prep_path.exists():
        prep = json.loads(prep_path.read_text())
        token_budget = prep[f"e5_prep_{lang_code}"].get("hq_tokens")

    out = {
        "exp": "e5",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"lang": args.lang, "arms": arms, "n_seeds": 1},
        f"e5_{lang_code}": metrics,
        "e5": {
            "token_budget": token_budget,
            "n_seeds": 1,
        },
        "notes": (
            f"E5 downstream CPT results for {args.lang}, one seed, arms {arms}. "
            "PPL from eval_ppl.py (held-out validation set, seq_len=512, "
            "non-overlapping blocks). MCQA from eval_mcqa.py on bali_mmlu "
            "(direct label log-prob scoring, no generation). Both trained with "
            "train.py --init_from_path_or_id models/Balinese-SmallLM-FilteredAll, "
            "1 epoch, per_device_batch=2 x grad_accum=8, seq_len=512, seed=42."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"e5_{lang_code}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {RESULTS_DIR / f'e5_{lang_code}.json'}")


if __name__ == "__main__":
    main()
