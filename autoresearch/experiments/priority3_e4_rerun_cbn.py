"""Cirebonese counterpart of priority3_e4_rerun.py: re-run E4 intrinsic evaluation on
the COMBINED pilot+scale-up Arm A/B data (400 docs/arm: 100-doc pilot + 300 new docs,
tag 'more1', this run). Does NOT write to ralph/results/e4_cbn.json (protected,
unchanged, still reflects the original pilot-scale result in report.md Section 5.5).

Writes: autoresearch/experiments/results/e4_cbn_rerun.json
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR
from e4_intrinsic_eval import distinct_n, self_bleu, coverage_delta_for_lang

RESULTS_OUT = CACHE_DIR.parent.parent / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)

LANG_CODE = "cbn"
ARM_PATHS = {
    "A": CACHE_DIR / "gen_cbn_A_combined_scaleup.jsonl",  # pilot(100) + more1(300) = 400
    "B": CACHE_DIR / "gen_cbn_B_combined_scaleup.jsonl",  # pilot(100) + more1(300) = 400
    "C": CACHE_DIR / "arm_c_cbn.jsonl",                    # unchanged, 19 docs
}


def load_docs(path):
    return [json.loads(l) for l in open(path)]


def main():
    metrics = {}
    passing_texts_by_arm = {}
    for arm, path in ARM_PATHS.items():
        docs = load_docs(path)
        passing = [d["text"] for d in docs if d.get("passed")]
        passing_texts_by_arm[arm] = passing
        n_docs = len(docs)
        n_lid_ok = sum(1 for d in docs if d.get("lid_ok"))
        slex_vals = [d["s_lexicon"] for d in docs if "s_lexicon" in d]
        lid_pass = round(100.0 * n_lid_ok / n_docs, 1) if n_docs else 0.0
        slex_mean = round(float(np.mean(slex_vals)), 4) if slex_vals else 0.0
        d2 = distinct_n(passing, 2) if passing else None
        sb = self_bleu(passing) if passing else None
        print(f"[{arm}] n_docs={n_docs} n_passing={len(passing)} lid_pass={lid_pass}% "
              f"slex_mean={slex_mean} distinct2={d2} self_bleu={sb}", flush=True)
        metrics[arm] = {
            "n_docs": n_docs,
            "n_passing": len(passing),
            "lid_pass_pct": lid_pass,
            "s_lexicon_mean": slex_mean,
            "distinct2": round(d2, 4) if d2 is not None else None,
            "self_bleu": round(sb, 4) if sb is not None else None,
        }

    print("computing coverage deltas (re-embed + reuse frozen E1 SAE/debiasing)...", flush=True)
    for arm in ("A", "B", "C"):
        delta, n_gap, extra = coverage_delta_for_lang(LANG_CODE, passing_texts_by_arm[arm])
        metrics[arm]["coverage_delta"] = round(delta, 4) if delta is not None else None
        metrics[arm]["n_gap_latents_checked"] = n_gap
        if extra:
            metrics[arm].update(extra)
        print(f"[{arm}] coverage_delta={delta} (of {n_gap} gap latents) extra={extra}", flush=True)

    out = {
        "exp": "priority3_e4_rerun_cbn",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "lang": "cirebonese",
            "arm_a_source": "gen_cbn_A_pilot.jsonl (100) + gen_cbn_A_more1.jsonl (300, generated this run)",
            "arm_b_source": "gen_cbn_B_full.jsonl (100) + gen_cbn_B_more1.jsonl (300, generated this run)",
            "arm_c_source": "arm_c_cbn.jsonl (19, unchanged)",
        },
        "e4_cbn_rerun": metrics,
        "notes": (
            "Re-run of E4 intrinsic eval (report.md Section 5.5's exact metric "
            "definitions/code) on Cirebonese Arm A/B after this run's scale-up (300 "
            "additional docs/arm, tag 'more1'), combined with the original 100-doc "
            "pilot for a 400-doc/arm total. Arm C unchanged (19 docs). Written to "
            "experiments/results/e4_cbn_rerun.json, NOT ralph/results/e4_cbn.json "
            "(unchanged, still reflects the original pilot-scale result)."
        ),
    }
    out_path = RESULTS_OUT / "e4_cbn_rerun.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {out_path}", flush=True)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
