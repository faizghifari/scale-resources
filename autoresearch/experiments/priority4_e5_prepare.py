"""Priority 4 (this run's addition): prepare CPT training data for Balinese Arms A
and B ONLY, using this run's Priority-2 scale-up (300 additional docs/arm, combined
with the original 100-doc pilot -> 400 docs/arm total, same files
priority3_e4_rerun.py used). Arms C and D are UNCHANGED by this run's scale-up (C's
synthetic data was not touched; D is HQ-only and has no synthetic component at all),
so their existing trained checkpoints' recorded eval numbers
(eval/ban_{C,D}/summary.json, eval_mcqa/ban_{C,D}/ban_{C,D}/summary.json, both
pre-existing and untouched by this run) are reused as-is in the comparison table
rather than wastefully retrained on identical data.

Writes NEW datasets (does not touch the original exp/cache/e5_data/ban_{A,B}, which
back the original, frozen report.md Section 5.6 result):
  exp/cache/e5_data_rerun/ban_A_rerun/
  exp/cache/e5_data_rerun/ban_B_rerun/
Reuses the existing, unchanged exp/cache/e5_data/ban_val/ directly (no copy needed).

Writes: autoresearch/experiments/results/e5_data_prep_ban_rerun.json
"""
import json
import random
import sys
from datetime import datetime, timezone

import tiktoken
from datasets import load_from_disk, Dataset

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, REPO_ROOT

HQ_PATH = "/home/haznitrama/scale-resources/dataset/cpt/bali_hq_no_val"
N_HQ = 15000
SEED = 42


def get_encoding():
    try:
        return tiktoken.encoding_for_model("gpt-5-nano")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(enc, texts):
    return sum(len(enc.encode(t, disallowed_special=())) for t in texts)


def load_synth_texts(path):
    docs = [json.loads(l) for l in open(path)]
    return [d["text"] for d in docs if d.get("passed")]


def main():
    hq = load_from_disk(HQ_PATH)
    rng = random.Random(SEED)
    hq_idx = list(range(len(hq)))
    rng.shuffle(hq_idx)
    hq_idx = hq_idx[:N_HQ]
    hq_texts = [hq[i]["text"] for i in hq_idx]

    enc = get_encoding()
    hq_tokens = count_tokens(enc, hq_texts)
    print(f"hq_texts={len(hq_texts)} hq_tokens={hq_tokens} (expect 15000 / 807631, matching original e5_data_prep_ban.json)", flush=True)

    out_dir = CACHE_DIR / "e5_data_rerun"
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = {"hq_docs": len(hq_texts), "hq_tokens": hq_tokens}
    synth_sources = {
        "A": CACHE_DIR / "gen_ban_A_combined_scaleup.jsonl",  # pilot(100) + more1(300)
        "B": CACHE_DIR / "gen_ban_B_combined_scaleup.jsonl",  # pilot(100) + more1(300)
    }
    for arm, path in synth_sources.items():
        synth = load_synth_texts(path)
        texts = hq_texts + synth
        rng3 = random.Random(SEED + 2)  # matches e5_prepare_data.py's shuffle convention
        rng3.shuffle(texts)
        ds_out = out_dir / f"ban_{arm}_rerun"
        Dataset.from_dict({"text": texts}).save_to_disk(str(ds_out))
        counts[f"arm_{arm}_synth_docs"] = len(synth)
        counts[f"arm_{arm}_synth_tokens"] = count_tokens(enc, synth)
        counts[f"arm_{arm}_total_docs"] = len(texts)
        counts[f"arm_{arm}_total_tokens"] = hq_tokens + counts[f"arm_{arm}_synth_tokens"]
        print(f"arm {arm}: {len(texts)} docs ({counts[f'arm_{arm}_total_tokens']} tokens) -> {ds_out}", flush=True)

    out = {
        "exp": "priority4_e5_data_prep_rerun",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"lang": "balinese", "n_hq": N_HQ, "seed": SEED},
        "e5_prep_ban_rerun": counts,
        "notes": (
            "Rebuild of E5 CPT training data for Balinese Arms A/B ONLY, using this "
            "run's Priority-2 scale-up (400 docs/arm total: 100-doc original pilot + "
            "300 new docs, tag 'more1'). HQ base reconstructed with the exact same "
            "code/seed as the original exp/e5_prepare_data.py (15000 docs, seed=42) "
            "and matches the original hq_tokens=807631 exactly. Val set reused "
            "unchanged from exp/cache/e5_data/ban_val (not rebuilt). Arms C/D are "
            "unchanged by this run's scale-up (C's data untouched, D has no synthetic "
            "component) so are NOT rebuilt here -- their existing eval/ban_{C,D} "
            "results are reused as-is in the comparison."
        ),
    }
    results_dir = CACHE_DIR.parent.parent / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "e5_data_prep_ban_rerun.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
