#!/usr/bin/env python
"""Phase 54 (#73): does the judge's quality label predict downstream training value?

THE QUESTION. Every filtering decision this programme has made assumes that "better"
synthetic documents make better models. Nothing has ever tested it. phase51 labelled
the whole Balinese synthetic pool with the phase39-certified judge (kappa 0.4588
against a 0.4742 human ceiling) and cut two corpora that differ in judged quality and
in nothing else we can measure:

    HIGH  11,940 docs  769,145 words  median 65  arm A 7977 / B 3963  (OK + GOOD)
    LOW   11,940 docs  768,331 words  median 65  arm A 7977 / B 3963  (BAD)

matched inside 20 length-decile x arm cells, token mismatch 0.11%. If judged quality
is real, HIGH trains a better model. If it is not, this is the experiment that says so
-- and it says so about the only quality instrument the programme has.

WHY THE DESIGN LOOKS ODD, AND WHY IT IS STILL THE RIGHT ONE.

Each stratum is ~1.15M ban_16k tokens. That is far too small to train on, and far too
small to matter inside a 52M-token real x4 mixture (2%). So both arms are TILED to a
common budget. Tiling is exactly the manipulation phase30 showed is catastrophic --
2.5x repetition cost 42.96 ppl on Cirebonese -- so this design deliberately spends
that cost. It is affordable here because it is spent IDENTICALLY on both arms:

    same K, same document count, same real component, same seed, same steps.

Repetition is therefore a shared constant, not a between-arm confound. What it does
cost is absolute quality: every model here will be bad, and none of these OOD numbers
belongs in a table next to phase07's. Only the HIGH-minus-LOW difference is the result.

TWO PAIRS, BECAUSE THEY ASK DIFFERENT THINGS.

    *_only     stratum alone, no real data. Nothing dilutes the quality signal, so
               this is the sensitive test. It is also the unrealistic one.
    *_real4x   real x4 plus the same tiled stratum. This is the setting a filtering
               decision is actually made for: does quality survive being 15% of a
               mixture that already contains every real Balinese token we have?

A result in the first and not the second would mean the judge measures something real
that is nonetheless too weak to matter in production -- which is a finding, and a
different one from "the judge measures nothing".

WHAT WOULD MAKE THIS UNINTERPRETABLE, stated in advance so it cannot be rationalised
afterwards. n=1 per cell. phase24 measured seed sd of 3.13-7.82 on Balinese OOD at
125.6M; at 33.5M on a tiled corpus it will not be smaller. A HIGH-LOW gap under ~8 ppl
is therefore NOT a result, in either direction, and must be reported as "no separation
detected at n=1" rather than as a null or a win. Seeds 43/44 are the follow-up if the
gap is interesting.

AND THE SIGN TO WATCH. s_lexicon -- the production filter's quality signal -- is
INVERTED on these very strata: mean 0.5482 on HIGH against 0.5756 on LOW. If HIGH also
trains WORSE, the judge is inverted too and the whole quality stack is suspect. If HIGH
trains better while s_lexicon says the opposite, that is direct evidence the judge and
the filter disagree about which corpus is good, and the judge is right.

Writes: experiments/results/phase54_quality_strata_train.json
"""
import argparse
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))
import phase02o_mixing_curve as base  # noqa: E402
from phase07_model_size_sweep import ood_ppl, n_params  # noqa: E402

STRATA = ROOT / "autoresearch/exp/cache/phase51_strata_ban"
DATA_ROOT = ROOT / "autoresearch/exp/cache/phase54_data"
MODEL_ROOT = ROOT / "autoresearch/exp/cache/phase54_models"
RESULTS = ROOT / "autoresearch/experiments/results/phase54_quality_strata_train.json"

# 33.5M params -- phase07's "small". Chosen because the whole point is a SMALL-corpus
# result: at 125.6M the tiled corpus would sit at 0.07 tok/param and measure nothing
# but memorisation of the repeats.
DIM, LAYERS, HEADS, FFN = 512, 8, 8, 1376
SEED = 42
# Target synthetic budget. 8x tiling of a 1.15M-token stratum. Large enough that the
# synthetic component is ~15% of the real x4 mixture, small enough that the pair of
# runs fits an evening on the 4060 Ti.
SYNTH_TILES = 8

CELLS = ["hi_only", "lo_only", "hi_real4x", "lo_real4x"]


def read_stratum(name):
    rows = []
    with open(STRATA / f"{name}.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def prepare(cell, tok):
    """Build the training set for one cell. Both arms get identical treatment."""
    out_dir = DATA_ROOT / cell
    if (out_dir / "dataset_info.json").exists() or (out_dir / "state.json").exists():
        print(f"  [{cell}] reusing", flush=True)
        return str(out_dir)

    from datasets import Dataset, concatenate_datasets, load_from_disk

    stratum = "high" if cell.startswith("hi") else "low"
    rows = read_stratum(stratum)
    texts = [r["text"] for r in rows]
    syn = Dataset.from_dict({"text": texts})

    parts = []
    if cell.endswith("real4x"):
        real = load_from_disk(base.REAL_TRAIN)
        parts.extend([real] * 4)
        print(f"  [{cell}] real {len(real):,} docs x4", flush=True)
    parts.extend([syn] * SYNTH_TILES)
    print(f"  [{cell}] synth {len(syn):,} docs x{SYNTH_TILES}", flush=True)

    combined = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
    combined = combined.shuffle(seed=SEED + 1)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    combined.save_to_disk(str(out_dir))
    return str(out_dir)


def train_one(name, data_dir, out_dir):
    """phase07's small-model launch, verbatim in its arguments so the optimisation
    is identical to every other 33.5M run in the programme."""
    cmd = [base.PY, "train.py",
           "--tokenizer_path_or_id", base.TOKENIZER,
           "--train_dirs", data_dir, "--val_dirs", base.REAL_VAL,
           "--output_dir", str(out_dir), "--seq_len", str(base.SEQ_LEN),
           "--seed", str(SEED), "--num_train_epochs", "1.0",
           "--per_device_train_batch_size", "16",
           "--gradient_accumulation_steps", "2",
           "--per_device_eval_batch_size", "8",
           "--learning_rate", str(base.LR), "--warmup_ratio", str(base.WARMUP_RATIO),
           "--dim", str(DIM), "--n_layers", str(LAYERS),
           "--n_heads", str(HEADS), "--intermediate_size", str(FFN),
           "--save_strategy", "epoch", "--save_total_limit", "1",
           "--eval_strategy", "epoch", "--report_to", "none",
           "--no_gradient_checkpointing"]
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    log = MODEL_ROOT / f"{name}.trainlog"
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0, str(log)


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return {
        "exp": "phase54_quality_strata_train",
        "task": "#73",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("does the phase39-certified judge's acceptable/BAD label predict "
                     "downstream training value, at matched length, arm and token count?"),
        "design": {
            "strata": str(STRATA),
            "synth_tiles": SYNTH_TILES,
            "params_M": round(n_params(DIM, LAYERS, FFN) / 1e6, 1),
            "seed": SEED,
            "noise_floor_note": ("phase24 seed sd on Balinese OOD is 3.13-7.82; a "
                                 "HIGH-LOW gap under ~8 ppl is not a result at n=1"),
            "s_lexicon_prior": {"HIGH": 0.5482, "LOW": 0.5756,
                                "note": "the production filter ranks these strata backwards"},
        },
        "cells": {},
    }


def save(r):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=2, ensure_ascii=False))


def verdict(res):
    """Read the two pairs. Refuses to call anything under the seed-noise floor."""
    out = {}
    for suffix in ("only", "real4x"):
        hi = (res["cells"].get(f"hi_{suffix}") or {}).get("ood_ppl")
        lo = (res["cells"].get(f"lo_{suffix}") or {}).get("ood_ppl")
        if hi is None or lo is None:
            out[suffix] = {"status": "incomplete"}
            continue
        gap = round(lo - hi, 2)  # positive = HIGH is better
        # RELATIVE FLOOR. phase24 measured a seed CV of 1.4-3.5% on Balinese OOD, not a
        # fixed number of ppl. An 8-ppl floor is right at 230 ppl and meaningless at
        # 4,700, where the same CV is ~165. Take whichever is larger.
        floor = max(8.0, 0.04 * (hi + lo) / 2)
        gh = (res["cells"].get(f"hi_{suffix}") or {}).get("grammar")
        gl = (res["cells"].get(f"lo_{suffix}") or {}).get("grammar")
        agree = None
        if gh is not None and gl is not None:
            agree = (gap > 0) == (gh > gl)
        if abs(gap) < floor:
            status = "no separation detected at n=1"
        elif agree is False:
            # Perplexity and grammar pointing opposite ways at n=1 is not a result in
            # either direction; saying "LOW better" while grammar says HIGH better
            # would be picking the metric that gives the louder answer.
            status = "metrics disagree -- OOD and grammar point opposite ways"
        else:
            status = "HIGH better" if gap > 0 else "LOW better -- judge inverted"
        out[suffix] = {
            "high_ood": hi, "low_ood": lo, "gap_low_minus_high": gap,
            "noise_floor_used": round(floor, 1),
            "grammar_high": gh, "grammar_low": gl,
            "metrics_agree": agree,
            "status": status,
        }
    res["verdict"] = out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma list of cells")
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base.TOKENIZER)
    res = load_results()
    save(res)

    todo = CELLS if not a.only else [c for c in CELLS if c in set(a.only.split(","))]

    for cell in todo:
        if cell in res["cells"] and "ood_ppl" in res["cells"][cell]:
            print(f"[{cell}] done, skipping", flush=True)
            continue
        print(f"=== {cell} ===", flush=True)
        data_dir = prepare(cell, tok)
        ntok, exact = base.count_tokens(tok, data_dir)
        print(f"  [{cell}] {ntok:,} ban_16k tokens "
              f"({'exact' if exact else 'estimated'}), "
              f"{ntok / n_params(DIM, LAYERS, FFN):.2f} tok/param", flush=True)
        if a.prepare_only:
            res["cells"].setdefault(cell, {})["train_tokens"] = ntok
            save(res)
            continue

        out_dir = MODEL_ROOT / cell
        out_dir.mkdir(parents=True, exist_ok=True)
        rc, secs, log = train_one(cell, data_dir, out_dir)
        if rc != 0:
            res["cells"][cell] = {"failed": True, "log": log}
            save(res)
            print(f"  FAILED rc={rc}; see {log}", flush=True)
            continue

        prim = base.eval_ppl(out_dir, base.REAL_VAL, "real")
        mp = base.score_minimal_pairs(out_dir, f"phase54__{cell}")
        ood = ood_ppl(out_dir, tok)
        res["cells"][cell] = {
            "stratum": "HIGH" if cell.startswith("hi") else "LOW",
            "recipe": "synthetic only" if cell.endswith("only") else "real x4 + stratum",
            "train_tokens": ntok,
            "train_seconds": round(secs, 1),
            "indist_ppl": prim.get("perplexity") or prim.get("ppl"),
            "ood_ppl": ood.get("ood_ppl"),
            "ood_detail": ood,
            "grammar": mp.get("structural_acc"),
            "log": log,
        }
        save(res)
        print(f"  OOD {ood.get('ood_ppl')}  in-dist {res['cells'][cell]['indist_ppl']}  "
              f"grammar {mp.get('structural_acc')}", flush=True)
        for sub in out_dir.glob("checkpoint-*"):
            shutil.rmtree(sub, ignore_errors=True)

    v = verdict(res)
    save(res)
    print(f"\n{'cell':14s}{'tokens':>13s}{'OOD':>10s}{'in-dist':>10s}{'grammar':>10s}")
    for c in CELLS:
        d = res["cells"].get(c) or {}
        if not d.get("ood_ppl"):
            continue
        print(f"{c:14s}{d['train_tokens']:>13,}{d['ood_ppl']:>10.2f}"
              f"{(d.get('indist_ppl') or float('nan')):>10.2f}"
              f"{(d.get('grammar') or float('nan')):>10.4f}")
    print()
    for k, d in v.items():
        print(f"  {k:8s} {d.get('status')}"
              + (f"  (HIGH {d['high_ood']} vs LOW {d['low_ood']}, gap {d['gap_low_minus_high']:+})"
                 if "gap_low_minus_high" in d else ""))
    print("\nPHASE54 COMPLETE")


if __name__ == "__main__":
    main()
