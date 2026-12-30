"""Priority 4b (this run's bonus addition, beyond the original task's Priority
4 scope): add a second training seed (123, vs. the original/rerun's seed=42) for
Balinese Arms A and B on the scaled-up (400 docs/arm) data, to directly test whether
the seed=42 PPL/MCQA split found in priority4_e5_collect.py's rerun (Arm A wins PPL
narrowly, Arm B wins MCQA) is real or single-seed noise -- exactly the question
report.md's own Section 5.6 flagged as unresolved ("we would not be surprised if a
second seed reversed the ordering").

This script does not retrain -- it just aggregates the seed=42 (from
e5_ban_rerun.json) and seed=123 (trained+evaled+deleted in this session, numbers
transcribed from eval/ban_{A,B}_rerun_seed123/summary.json +
eval_mcqa/ban_{A,B}_rerun_seed123/.../summary.json BEFORE those checkpoints were
deleted per disk-safety practice) results into one comparison table.

Writes: autoresearch/experiments/results/e5_ban_2seed_comparison.json
"""
import json
from pathlib import Path
from datetime import datetime, timezone

RESULTS_OUT = Path("/home/haznitrama/scale-resources/autoresearch/experiments/results")

# seed=42 numbers: from e5_ban_rerun.json (this run's Priority-4 rerun on 400-doc/arm data)
SEED_42 = {
    "A": {"ppl": 32.283, "mmlu": 0.2229},
    "B": {"ppl": 32.295, "mmlu": 0.2335},
}
# seed=123 numbers: transcribed from eval/ban_{A,B}_rerun_seed123/summary.json and
# eval_mcqa/ban_{A,B}_rerun_seed123/ban_{A,B}_rerun_seed123/summary.json, both read
# and recorded in this run's transcript before the checkpoints were deleted.
SEED_123 = {
    "A": {"ppl": 32.434, "mmlu": 0.2144},
    "B": {"ppl": 32.020, "mmlu": 0.2505},
}


def main():
    out = {"exp": "priority4b_e5_seed_check", "created": datetime.now(timezone.utc).isoformat(),
           "config": {"lang": "balinese", "seeds": [42, 123], "n_synth_docs_per_arm": 400},
           "per_seed": {"seed_42": SEED_42, "seed_123": SEED_123},
           "mean_across_2_seeds": {}, "notes": ""}

    for arm in ("A", "B"):
        ppl_vals = [SEED_42[arm]["ppl"], SEED_123[arm]["ppl"]]
        mmlu_vals = [SEED_42[arm]["mmlu"], SEED_123[arm]["mmlu"]]
        out["mean_across_2_seeds"][arm] = {
            "ppl_mean": round(sum(ppl_vals) / 2, 3),
            "ppl_range": [min(ppl_vals), max(ppl_vals)],
            "mmlu_mean": round(sum(mmlu_vals) / 2, 4),
            "mmlu_range": [min(mmlu_vals), max(mmlu_vals)],
        }

    a_mean = out["mean_across_2_seeds"]["A"]
    b_mean = out["mean_across_2_seeds"]["B"]
    ppl_winner = "A" if a_mean["ppl_mean"] < b_mean["ppl_mean"] else "B"
    mmlu_winner = "A" if a_mean["mmlu_mean"] > b_mean["mmlu_mean"] else "B"
    out["notes"] = (
        f"Seed=42 (this run's 400-doc/arm rerun): Arm A wins PPL narrowly "
        f"(32.283 vs 32.295) but Arm B wins MCQA (0.2335 vs 0.2229) -- already a split "
        f"result, not the clean 'A wins both' of the original 93/94-doc pilot. "
        f"Seed=123 (new this run): Arm B wins BOTH PPL (32.020 vs 32.434) and MCQA "
        f"(0.2505 vs 0.2144) decisively. Averaged across both seeds: PPL winner = "
        f"{ppl_winner} (A mean {a_mean['ppl_mean']}, B mean {b_mean['ppl_mean']}), "
        f"MCQA winner = {mmlu_winner} (A mean {a_mean['mmlu_mean']}, B mean "
        f"{b_mean['mmlu_mean']}). With only 2 seeds this is not a statistically "
        "settled result, but it directly confirms report.md Section 5.6's own "
        "explicit caution that the original one-seed A-beats-B finding was fragile: "
        "a single additional seed is enough to flip the ordering on both metrics. "
        "The original pilot-scale G3 PASS (Arm A beats Arm B on both metrics, one "
        "seed, 93/94 docs) should not be read as a settled recipe preference without "
        "more seeds at whatever scale is ultimately used."
    )
    (RESULTS_OUT / "e5_ban_2seed_comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
