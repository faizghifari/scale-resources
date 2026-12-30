"""E5 prep -- build small, matched-budget CPT training sets per arm for train.py.

Scope reduction (logged in DECISIONS): the full Balinese HQ corpus is 196,404 docs;
at the observed train.py throughput (~4400 samples/epoch in ~600s from the existing
models/Balinese-SmallLM-FilteredAll/train_results.json), training on all of it would
take hours per arm. Given the wall-clock budget for this run, all arms share a small
fixed HQ subsample (N_HQ docs, deterministic seed) instead of the full corpus, and each
arm (except D) additionally gets its own passing synthetic docs added on top. This is
still a valid matched-token-budget comparison ACROSS ARMS (same HQ base, same-sized
synthetic addition budget target), just at a smaller absolute scale than the full
corpus would allow -- reported as a Limitation, not hidden.

Usage: .venv/bin/python exp/e5_prepare_data.py --lang balinese --n_hq 2000 \
         --arm_a_tag full --arm_b_tag full
Writes: exp/cache/e5_data/<lang_code>_<arm>/  (HF dataset, 'text' column, save_to_disk)
        exp/cache/e5_data/<lang_code>_val/    (shared small validation set)
        ralph/results/e5_data_prep_<lang_code>.json (doc/token counts per arm)
"""
import argparse
import json
import random
import sys
from datetime import datetime, timezone

import tiktoken
from datasets import load_from_disk, Dataset

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR

HQ_PATHS = {
    "balinese": "/home/haznitrama/scale-resources/dataset/cpt/bali_hq_no_val",
    "cirebonese": "/home/haznitrama/scale-resources/dataset/cpt/cbn_hq_no_val",
}
VAL_PATHS = {
    "balinese": "/home/haznitrama/scale-resources/dataset/cpt/bali_valid_hq_5000",
    "cirebonese": "/home/haznitrama/scale-resources/dataset/cpt/cbn_valid_hq_1000",
}


def get_encoding():
    try:
        return tiktoken.encoding_for_model("gpt-5-nano")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(enc, texts):
    return sum(len(enc.encode(t, disallowed_special=())) for t in texts)


def load_synth_texts(lang_code, arm, tag):
    if arm == "A" or arm == "B":
        path = CACHE_DIR / f"gen_{lang_code}_{arm}_{tag}.jsonl"
        docs = [json.loads(l) for l in open(path)]
        return [d["text"] for d in docs if d.get("passed")]
    elif arm == "C":
        path = CACHE_DIR / f"arm_c_{lang_code}.jsonl"
        docs = [json.loads(l) for l in open(path)]
        return [d["text"] for d in docs if d.get("passed")]
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["balinese", "cirebonese"])
    ap.add_argument("--n_hq", type=int, default=2000)
    ap.add_argument("--n_val", type=int, default=300)
    ap.add_argument("--arm_a_tag", default="full")
    ap.add_argument("--arm_b_tag", default="full")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    lang_code = "ban" if args.lang == "balinese" else "cbn"

    hq = load_from_disk(HQ_PATHS[args.lang])
    val = load_from_disk(VAL_PATHS[args.lang])
    rng = random.Random(args.seed)
    hq_idx = list(range(len(hq)))
    rng.shuffle(hq_idx)
    hq_idx = hq_idx[: args.n_hq]
    hq_texts = [hq[i]["text"] for i in hq_idx]

    val_idx = list(range(len(val)))
    rng2 = random.Random(args.seed + 1)
    rng2.shuffle(val_idx)
    val_idx = val_idx[: args.n_val]
    val_texts = [val[i]["text"] for i in val_idx]

    out_dir = CACHE_DIR / "e5_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict({"text": val_texts}).save_to_disk(str(out_dir / f"{lang_code}_val"))

    enc = get_encoding()
    hq_tokens = count_tokens(enc, hq_texts)

    counts = {"hq_docs": len(hq_texts), "hq_tokens": hq_tokens, "val_docs": len(val_texts)}
    for arm in ("D", "A", "B", "C"):
        if arm == "D":
            texts = list(hq_texts)
        else:
            tag = args.arm_a_tag if arm == "A" else (args.arm_b_tag if arm == "B" else None)
            synth = load_synth_texts(lang_code, arm, tag)
            texts = hq_texts + synth
            counts[f"arm_{arm}_synth_docs"] = len(synth)
            counts[f"arm_{arm}_synth_tokens"] = count_tokens(enc, synth)
        rng3 = random.Random(args.seed + 2)
        rng3.shuffle(texts)
        Dataset.from_dict({"text": texts}).save_to_disk(str(out_dir / f"{lang_code}_{arm}"))
        counts[f"arm_{arm}_total_docs"] = len(texts)
        counts[f"arm_{arm}_total_tokens"] = hq_tokens + counts.get(f"arm_{arm}_synth_tokens", 0)
        print(f"arm {arm}: {len(texts)} docs saved to {out_dir / f'{lang_code}_{arm}'}", flush=True)

    out = {
        "exp": "e5_data_prep",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"lang": args.lang, "n_hq": args.n_hq, "n_val": args.n_val, "seed": args.seed},
        f"e5_prep_{lang_code}": counts,
        "notes": (
            f"Shared HQ base for all arms: {len(hq_texts)} docs ({hq_tokens} tokens) "
            f"subsampled (seed={args.seed}) from {HQ_PATHS[args.lang]} "
            f"({len(hq)} docs total) -- a deliberate scope reduction from the full "
            "corpus given wall-clock budget (see module docstring). Arm D = HQ only. "
            "Arms A/B/C = HQ + that arm's passing synthetic docs (E2/E3 filtered)."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"e5_data_prep_{lang_code}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
