"""Priority 10 (task #8, this run): rebuild CPT training data for Balinese Arms A/B
at the new ~1M-token/arm scale (priority6_scaleup_1m.py's output), per user's explicit
direction to scale from 400 docs/arm (~5.6% synthetic share of the CPT mix) directly to
~1M tokens/arm (~54-60% synthetic share) rather than the originally-planned 2000
docs/arm, in order to get a training/PPL signal large enough to trust.

Same HQ base construction as the original exp/e5_prepare_data.py and the prior
priority4_e5_prepare.py rerun (15,000 docs, seed=42, from dataset/cpt/bali_hq_no_val)
-- hq_tokens must again equal 807,631 to confirm parity. Val set reused unchanged from
exp/cache/e5_data/ban_val (never rebuilt across any of these reruns).

Arms C and D are NOT rebuilt here (same rationale as priority4: C's synthetic data
was not touched this run, D has no synthetic component at all) -- their existing
eval/ban_{C,D} results remain the small-scale reference points in the final comparison.

Writes:
  exp/cache/e5_data_1m/ban_A_1m/   (HF dataset, 'text' column)
  exp/cache/e5_data_1m/ban_B_1m/
  experiments/results/priority10_e5_data_prep_1m.json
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
    print(f"hq_texts={len(hq_texts)} hq_tokens={hq_tokens} (expect 15000 / 807631, matching original e5_data_prep_ban.json)", flush=True)
    assert hq_tokens == 807631, f"HQ base mismatch: got {hq_tokens}, expected 807631"

    out_dir = CACHE_DIR / "e5_data_1m"
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = {"hq_docs": len(hq_texts), "hq_tokens": hq_tokens}
    synth_sources = {
        "A": CACHE_DIR / "gen_ban_A_1m.jsonl",
        "B": CACHE_DIR / "gen_ban_B_1m.jsonl",
    }
    for arm, path in synth_sources.items():
        synth = load_synth_texts(path)
        texts = hq_texts + synth
        rng3 = random.Random(SEED + 2)  # matches e5_prepare_data.py's shuffle convention
        rng3.shuffle(texts)
        ds_out = out_dir / f"ban_{arm}_1m"
        Dataset.from_dict({"text": texts}).save_to_disk(str(ds_out))
        counts[f"arm_{arm}_synth_docs"] = len(synth)
        counts[f"arm_{arm}_synth_tokens"] = count_tokens(enc, synth)
        counts[f"arm_{arm}_total_docs"] = len(texts)
        counts[f"arm_{arm}_total_tokens"] = hq_tokens + counts[f"arm_{arm}_synth_tokens"]
        counts[f"arm_{arm}_synth_share_pct"] = round(100.0 * counts[f"arm_{arm}_synth_tokens"] / counts[f"arm_{arm}_total_tokens"], 1)
        print(f"arm {arm}: {len(texts)} docs ({counts[f'arm_{arm}_total_tokens']} tokens, "
              f"{counts[f'arm_{arm}_synth_share_pct']}% synthetic) -> {ds_out}", flush=True)

    out = {
        "exp": "priority10_e5_data_prep_1m",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"lang": "balinese", "n_hq": N_HQ, "seed": SEED},
        "e5_prep_ban_1m": counts,
        "notes": (
            "CPT training data for Balinese Arms A/B at the priority6 1M-token/arm "
            "scale-up. HQ base identical to every prior run (15000 docs, seed=42, "
            "807631 tokens). Arms C/D unchanged/not rebuilt (C's data untouched this "
            "run, D has no synthetic component) -- existing eval/ban_{C,D} results "
            "remain the small-scale reference points."
        ),
    }
    results_dir = CACHE_DIR.parent.parent / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "priority10_e5_data_prep_1m.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
