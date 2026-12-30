"""E3 arm C -- subsample the PRIOR workspace's topic-based synthetic dataset
(dataset/synthetic_gen_parallel_subsets, 'filtered_heuristic' split -- already LID+
heuristic filtered by the prior pipeline) to a token budget matched to arm A, so E4/E5
compare arms at matched token count rather than matched doc count.

Usage: .venv/bin/python exp/e3_arm_c.py --lang balinese --target_tokens 50000
Writes: ralph/results/e3_<lang>_C.json
        exp/cache/arm_c_<lang_code>.jsonl (subsampled docs, re-scored with our own
        LID + S_lexicon so E4 comparisons use the same yardstick across all arms)
"""
import argparse
import json
import random
import sys
from datetime import datetime, timezone

import tiktoken
from datasets import load_from_disk

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR
from lexicon_utils import s_lexicon_score
from lid_utils import check_text

SYNTH_PATH = "/home/haznitrama/scale-resources/dataset/synthetic_gen_parallel_subsets"
LANG_COL = {"balinese": "balinese", "cirebonese": "cirebonese"}


def get_encoding():
    try:
        return tiktoken.encoding_for_model("gpt-5-nano")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["balinese", "cirebonese"])
    ap.add_argument("--target_tokens", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = load_from_disk(SYNTH_PATH)["filtered_heuristic"]
    col = LANG_COL[args.lang]
    n = len(ds)
    rng = random.Random(args.seed)
    idx = list(range(n))
    rng.shuffle(idx)

    enc = get_encoding()
    lang_code = "ban" if args.lang == "balinese" else "cbn"

    docs = []
    total_tokens = 0
    for i in idx:
        text = ds[i][col]
        if not text or not text.strip():
            continue
        ntok = len(enc.encode(text, disallowed_special=()))
        docs.append({"text": text, "tokens": ntok})
        total_tokens += ntok
        if total_tokens >= args.target_tokens:
            break

    # re-score with our own LID + S_lexicon for apples-to-apples E4 comparison
    n_lid_ok = 0
    slex_sum = 0.0
    for d in docs:
        lid_ok, lid_reason, lid_label, lid_prob = check_text(d["text"], args.lang)
        slex = s_lexicon_score(d["text"], args.lang)
        d["lid_ok"] = lid_ok
        d["lid_reason"] = lid_reason
        d["s_lexicon"] = slex
        d["passed"] = bool(lid_ok and slex >= 0.15)
        n_lid_ok += int(lid_ok)
        slex_sum += slex

    n_docs = len(docs)
    n_pass = sum(1 for d in docs if d["passed"])
    lid_pass_rate = round(100.0 * n_lid_ok / n_docs, 1) if n_docs else 0.0
    pass_rate = round(100.0 * n_pass / n_docs, 1) if n_docs else 0.0
    slex_mean = round(slex_sum / n_docs, 4) if n_docs else 0.0

    key_ns = f"e3_C_{lang_code}"
    out = {
        "exp": "e3",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "lang": args.lang,
            "arm": "C",
            "source": f"{SYNTH_PATH} :: filtered_heuristic",
            "target_tokens": args.target_tokens,
            "seed": args.seed,
        },
        key_ns: {
            "n_docs": n_docs,
            "total_tokens": total_tokens,
            "lid_pass_rate_pct": lid_pass_rate,
            "pass_rate_pct": pass_rate,
            "s_lexicon_mean": slex_mean,
        },
        "notes": (
            f"Arm C ({args.lang}): {n_docs} docs sampled (seed={args.seed}) from the "
            f"prior workspace's already-filtered topic-based synthetic set "
            f"(dataset/synthetic_gen_parallel_subsets['filtered_heuristic'], "
            f"{len(ds)} rows total) until reaching >={args.target_tokens} tokens "
            f"(actual: {total_tokens}). Re-scored with THIS run's own LID "
            f"(models/glotlid) + simplified S_lexicon (exp/lexicon_utils.py) rather "
            "than trusting the prior pipeline's own filter, so E4's cross-arm "
            f"comparison uses one consistent yardstick: LID pass rate {lid_pass_rate}%, "
            f"S_lexicon-pass rate {pass_rate}%, mean S_lexicon {slex_mean}."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"e3_{lang_code}_C.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    with open(CACHE_DIR / f"arm_c_{lang_code}.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(json.dumps(out[key_ns], indent=2))


if __name__ == "__main__":
    main()
