"""Priority 15: rebuild CPT training data for Balinese Arm A using the FRESH,
from-scratch generation (priority14) sourced from the diversity-filtered, full-scale
exemplar pool (625,432 exemplars, vs. the original 661 that caused ~12.6x reuse and
Arm A losing to Arm B in the completed 5-seed comparison, priority11).

Same HQ base construction as every prior run (15,000 docs, seed=42, 807,631 tokens --
assert-checked). Val set reused unchanged. Arm B is NOT touched here -- its 5-seed
result (priority11) is the fixed reference this new Arm A gets compared against.
Cirebonese is skipped (no base checkpoint for CPT continuation, per
synthetic_generation_findings.md Section 5 -- unchanged all session).

Writes:
  exp/cache/e5_data_filtered/ban_A_filtered/
  experiments/results/priority15_e5_data_prep_filtered.json
"""
import json
import random
import sys
from datetime import datetime, timezone

import tiktoken
from datasets import load_from_disk, Dataset

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR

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
    return [d["text"] for d in docs if d.get("passed") and d.get("text")]


def main():
    hq = load_from_disk(HQ_PATH)
    rng = random.Random(SEED)
    hq_idx = list(range(len(hq)))
    rng.shuffle(hq_idx)
    hq_idx = hq_idx[:N_HQ]
    hq_texts = [hq[i]["text"] for i in hq_idx]

    enc = get_encoding()
    hq_tokens = count_tokens(enc, hq_texts)
    print(f"hq_texts={len(hq_texts)} hq_tokens={hq_tokens} (expect 15000 / 807631)", flush=True)
    assert hq_tokens == 807631, f"HQ base mismatch: got {hq_tokens}, expected 807631"

    out_dir = CACHE_DIR / "e5_data_filtered"
    out_dir.mkdir(parents=True, exist_ok=True)

    synth_path = CACHE_DIR / "gen_ban_A_filtered_v1.jsonl"
    synth = load_synth_texts(synth_path)
    texts = hq_texts + synth
    rng3 = random.Random(SEED + 2)
    rng3.shuffle(texts)
    ds_out = out_dir / "ban_A_filtered"
    Dataset.from_dict({"text": texts}).save_to_disk(str(ds_out))

    synth_tokens = count_tokens(enc, synth)
    total_tokens = hq_tokens + synth_tokens
    counts = {
        "hq_docs": len(hq_texts), "hq_tokens": hq_tokens,
        "synth_docs": len(synth), "synth_tokens": synth_tokens,
        "total_docs": len(texts), "total_tokens": total_tokens,
        "synth_share_pct": round(100.0 * synth_tokens / total_tokens, 1),
    }
    print(json.dumps(counts, indent=2), flush=True)

    out = {
        "exp": "priority15_e5_data_prep_filtered",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"lang": "balinese", "n_hq": N_HQ, "seed": SEED,
                    "synth_source": "exp/cache/gen_ban_A_filtered_v1.jsonl (priority14, filtered-pool regeneration)"},
        "e5_prep_ban_A_filtered": counts,
        "notes": (
            "CPT training data for Balinese Arm A using priority14's fresh, "
            "from-scratch generation sourced from the diversity-filtered full-scale "
            "exemplar pool (625,432 exemplars). HQ base identical to every prior run. "
            "Arm B not rebuilt -- its priority11 5-seed result is the fixed reference."
        ),
    }
    results_dir = CACHE_DIR.parent.parent / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "priority15_e5_data_prep_filtered.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
