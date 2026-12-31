"""Ceiling experiments: how far can ALL of the data take a model?

  ceiling.py perms                 shuffled doc orders for real / neigh (sel/{real,neigh}_perm_<lang>.npy)
  ceiling.py smoke                 short timing runs: 350M from scratch, LoRA CPT candidates (00_smoke_*)
  ceiling.py a                     ceiling A grid (7x_ceilA_*)
  ceiling.py b BASE_TAG BUDGET     ceiling B: base-model eval + real-only and full-mix CPT per language

Ceiling A: from scratch, ONE fixed composition = everything we have (real x4 + all leak-free synthetic
+ all neighbour), trained on a fraction f of it for one pass, at 17M / 125M / ~320M. A loss(N, D) fit
then gives the best reachable value and the asymptote. f scales every part, so the composition is the
same in every cell; real at f=1/8 is a shuffled half of the real docs.
Spec names carry a priority digit (longest jobs first) because workers claim specs in name order.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

S4 = Path(os.environ.get("S4_ROOT", "/root/s4"))
D = S4 / "dv"
M = 1_000_000
LANGS = ["ban", "cbn", "min", "ace", "bug"]
BASES = {
    "sl8b": {"base": "/root/models/hf/Llama-SEA-LION-v3-8B-IT", "load_4bit": True, "micro": 1},
    "gsl2b": {"base": "aisingapore/Gemma-SEA-LION-v4.5-E2B-IT", "load_4bit": False, "micro": 1},
}


def ntok(lang, comp, idx=None):
    off = np.load(S4 / "tok_parts" / lang / f"{comp}.off.npy")
    lens = np.diff(off)
    return int(lens[np.load(D / idx)].sum() if idx else lens.sum())


def perms():
    for lang in LANGS:
        for comp in ("real", "neigh"):
            n = len(np.load(S4 / "tok_parts" / lang / f"{comp}.off.npy")) - 1
            np.save(D / "sel" / f"{comp}_perm_{lang}.npy", np.random.default_rng(7).permutation(n))
    print("perms written")


def comps_a(lang, f):
    R, S, N = ntok(lang, "real"), ntok(lang, "syn", f"sel/syn_noleak_{lang}.npy"), ntok(lang, "neigh")
    r = 4 * f
    real = ({"comp": "real", "idx": f"sel/real_perm_{lang}.npy", "tokens": float(r * R)} if r < 1
            else {"comp": "real", "repeats": int(r)})
    out = [real, {"comp": "syn", "idx": f"sel/syn_noleak_{lang}.npy"},
           {"comp": "neigh", "idx": f"sel/neigh_perm_{lang}.npy"}]
    if f < 1:
        out[1]["tokens"] = float(f * S)
        out[2]["tokens"] = float(f * N)
    return out, 4 * R + S + N


# (size, fraction) -> priority digit; longest first
GRID_A = {("large", 0.5): 0, ("large", 0.25): 1, ("base", 1.0): 2, ("large", 0.125): 3, ("base", 0.5): 4,
          ("base", 0.25): 5, ("proxy", 1.0): 6, ("base", 0.125): 7, ("proxy", 0.5): 8,
          ("proxy", 0.25): 9, ("proxy", 0.125): 9}
SAVE_A = {("large", 0.5), ("base", 1.0), ("proxy", 1.0)}   # kept for re-scoring under other protocols


def a():
    for lang in LANGS:
        for (size, f), p in GRID_A.items():
            comps, full = comps_a(lang, f)
            name = f"7{p}_ceilA_{size}_{lang}_f{int(f * 1000):04d}_s0"
            spec = {"name": name, "lang": lang, "size": size, "seed": 0, "save": (size, f) in SAVE_A,
                    "components": comps, "ceil_frac": f, "ceil_full_tokens": full}
            (D / "queue" / f"{name}.json").write_text(json.dumps(spec))
        print(lang, "full mixture", f"{full / M:.0f}M tokens")


def smoke():
    lang = "ban"
    spec = {"name": "00_smoke_large_ban", "lang": lang, "size": "large", "seed": 0, "save": False,
            "components": [{"comp": "syn", "idx": f"sel/syn_noleak_{lang}.npy", "tokens": 5e6}]}
    (D / "queue" / f"{spec['name']}.json").write_text(json.dumps(spec))
    for i, (tag, b) in enumerate(BASES.items()):
        spec = {"name": f"0{i + 1}_smoke_cpt_{tag}_ban", "kind": "cpt", "lang": lang, "seed": 0, **b,
                "budget": 3e6, "max_steps": 40, "save": False,
                "components": [{"comp": "real", "repeats": 0.1},
                               {"comp": "syn", "idx": f"sel/syn_noleak_{lang}.npy", "frac": 0.5}]}
        (D / "queue" / f"{spec['name']}.json").write_text(json.dumps(spec))
    print("queued smoke tests")


def b(tag, budget):
    """Per language: base eval (budget 0), real-only CPT, full-mix CPT, same optimiser-token budget.
    real-only repeats real up to the budget (max 4 passes); full-mix keeps 1 pass of real (capped at
    half the budget) and splits the rest evenly between leak-free synthetic and neighbour."""
    budget = float(budget)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASES[tag]["base"])
    from datasets import load_from_disk
    for lang in LANGS:
        sample = load_from_disk(str(S4 / "parts" / lang / "real"))["text"]
        n16 = ntok(lang, "real")
        # base-tokenizer size of real, estimated from a 2,000-doc sample's token ratio to ours
        idx = np.random.default_rng(0).choice(len(sample), min(2000, len(sample)), replace=False)
        off = np.load(S4 / "tok_parts" / lang / "real.off.npy")
        ours = int(sum(off[i + 1] - off[i] for i in idx))
        theirs = sum(len(tok(sample[int(i)], add_special_tokens=False)["input_ids"]) + 1 for i in idx)
        R = n16 * theirs / ours
        r_only = min(4.0, budget / R)
        r_mix = min(1.0, 0.5 * budget / R)
        cells = {"base": (0, []),
                 "real": (budget, [{"comp": "real", "repeats": round(r_only, 4)}]),
                 "mix": (budget, [{"comp": "real", "repeats": round(r_mix, 4)},
                                  {"comp": "syn", "idx": f"sel/syn_noleak_{lang}.npy", "frac": 0.5},
                                  {"comp": "neigh", "idx": f"sel/neigh_perm_{lang}.npy", "frac": 0.5}])}
        for cell, (bud, comps) in cells.items():
            pr = {"base": 9, "real": 5, "mix": 5}[cell]
            name = f"6{pr}_ceilB_{tag}_{lang}_{cell}_s0"
            spec = {"name": name, "kind": "cpt", "lang": lang, "seed": 0, **BASES[tag], "budget": bud,
                    "components": comps, "save": cell != "base", "real_tokens_est": round(R)}
            (D / "queue" / f"{name}.json").write_text(json.dumps(spec))
        print(lang, f"real ~{R / M:.1f}M base tokens; real-only x{r_only:.2f}, mix real x{r_mix:.2f}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
