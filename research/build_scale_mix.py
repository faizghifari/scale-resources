#!/usr/bin/env python
"""Build the real+synthetic mixes for the S1.11 synthetic-scaling curve.

The question S1.9 could not answer: the mixture helped at 6.7M synthetic
tokens against 22.8M real, but nobody knows whether that gain keeps paying
or saturates immediately. This slices ONE filtered corpus into nested
token budgets so every cell differs in synthetic QUANTITY and nothing else
-- same generator, same recipe, same filter, same real half, same seed.

Nesting matters: the 25M slice is a prefix of the 50M slice is a prefix of
the 100M slice. A non-nested sample would confound "more tokens" with
"different tokens".

    python research/build_scale_mix.py \\
        --synth dataset/synthetic_clean/ban_100M/clean.jsonl \\
        --real dataset/cpt/ban_clean_v6_train \\
        --budgets 6.7 25 50 100 --prefix ban_mix100
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset, load_from_disk, concatenate_datasets

CH_PER_TOK = 3.99


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True, help="filtered clean.jsonl")
    ap.add_argument("--real", default="dataset/cpt/ban_clean_v6_train")
    ap.add_argument("--budgets", nargs="+", type=float, required=True,
                    help="synthetic token budgets in MILLIONS")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out-root", default="dataset/cpt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle-seed", type=int, default=0,
                    help="shuffle the synthetic rows before cutting budgets; required "
                         "for a merged corpus whose file order is host order")
    a = ap.parse_args()

    real = load_from_disk(a.real).select_columns(["text"])
    real_ch = sum(len(t) for t in real["text"])
    print(f"real  {len(real):>8,} rows  {real_ch/CH_PER_TOK/1e6:6.2f}M tok")

    # Stream once, cutting at each budget. Budgets must be ascending so the
    # slices nest; sorting here rather than trusting the caller.
    budgets = sorted(a.budgets)
    targets = [int(b * 1e6 * CH_PER_TOK) for b in budgets]

    # Budgets are PREFIXES of the file, which is only a valid sample when the file
    # order is arbitrary. ban_107M_llamatuned is a MERGE of four generation runs
    # (one host per block of shards), so its head is one host's output and a 6.7M
    # prefix would be a single batch rather than a slice of the corpus. Shuffling
    # once before cutting keeps the cells nested (same order for every budget) and
    # makes each one representative. --shuffle-seed 0 keeps the old behaviour.
    all_texts = [json.loads(line)["text"] for line in open(a.synth, encoding="utf-8")]
    if a.shuffle_seed:
        import random as _r
        _r.Random(a.shuffle_seed).shuffle(all_texts)
        print(f"shuffled {len(all_texts):,} synthetic rows with seed {a.shuffle_seed}")
    texts, ch, cuts = [], 0, {}
    bi = 0
    for t in all_texts:
        if bi >= len(targets):
            break
        texts.append(t)
        ch += len(t)
        while bi < len(targets) and ch >= targets[bi]:
            cuts[budgets[bi]] = len(texts)
            bi += 1
    for b in budgets:
        if b not in cuts:
            cuts[b] = len(texts)
            print(f"WARNING: corpus exhausted before {b}M -- cell is short")

    manifest = []
    for b in budgets:
        n = cuts[b]
        syn = Dataset.from_dict({"text": texts[:n]})
        syn_ch = sum(len(t) for t in texts[:n])
        mix = concatenate_datasets([real, syn]).shuffle(seed=a.seed)
        out = f"{a.out_root}/{a.prefix}_{str(b).replace('.', 'p')}M"
        mix.save_to_disk(out)
        row = {"budget_M": b, "synth_rows": n, "synth_tok_M": round(syn_ch / CH_PER_TOK / 1e6, 2),
               "real_tok_M": round(real_ch / CH_PER_TOK / 1e6, 2),
               "total_tok_M": round((real_ch + syn_ch) / CH_PER_TOK / 1e6, 2),
               "rows": len(mix), "path": out, "shuffle_seed": a.shuffle_seed,
               "synth_source": a.synth}
        manifest.append(row)
        print(json.dumps(row))

    Path(a.out_root).mkdir(parents=True, exist_ok=True)
    mp = Path(a.out_root) / f"{a.prefix}_manifest.json"
    mp.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {mp}")


if __name__ == "__main__":
    main()
