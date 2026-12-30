"""Phase 07: is 33.5M big enough, and does the synthetic verdict flip at GPT-2 scale?

WHY
---
Every conclusion in this programme is at ONE model size -- 33.5M parameters --
inherited from the phase02c scaling curve and never revisited against the actual
objective, which is a model that generates plausible Balinese/Cirebonese. That
is a load-bearing assumption and it has two problems.

1. CAPABILITY IS UNTESTED AT THIS SIZE. GPT-2 (124M) is the canonical
   demonstration that unsupervised pretraining yields plausible generation.
   BabyLM shows much smaller models acquire grammar, but grammar is not
   generation quality. We have never asked whether 33.5M can write acceptable
   Balinese, only whether it scores well.

2. THE SYNTHETIC VERDICT IS PROBABLY SIZE-CONDITIONAL, AND IN THE DIRECTION THAT
   MAKES OUR NEGATIVE RESULT SUSPECT. A 33.5M model wants ~670M tokens at
   Chinchilla-optimal. We have 13.0M real; repeating to x4 gives 51M, which
   already carries the model most of the way it can usefully go, so synthetic
   data has little room to contribute. A 182M model wants ~3.6B tokens.
   Repeating 13.0M that far is ~275 epochs, which will certainly memorise. That
   is exactly the regime where synthetic data should become necessary -- and it
   is the regime the shipped model is meant to live in.

So "synthetic data does not help" may be an artifact of choosing a model small
enough that repetition suffices. This file tests that directly.

DESIGN
------
Two data recipes crossed with three sizes. The recipes are the two best things
found so far, one from each side of the argument:

    real4x            13.0M real x4, no synthetic   (best on perplexity, x4 is
                      where grammar peaks -- past it, repetition buys only PPL)
    mix_300M_real4x   real x4 + 300M synthetic      (best topical breadth: zero
                      10-gram overlap with the real corpus, highest diversity)

    size      dim   layers  heads  ffn     params    tokens/param at real4x
    small     512     8       8    1376     33.5M     1.53
    gpt2      768    12      12    3072    125.6M     0.41
    large     768    18      12    3072    182.2M     0.28

Depth-only scaling from gpt2 to large keeps width fixed, so the two larger
points differ in one variable rather than two.

The prediction that makes this worth running: if the synthetic verdict is
size-conditional, the real4x-minus-mix gap should NARROW or REVERSE as size
grows, because the larger models exhaust what 51M repeated tokens can teach
while the mixture still has 359M distinct tokens to offer.

EVALUATION -- READ THIS BEFORE QUOTING ANY NUMBER FROM THIS FILE
----------------------------------------------------------------
In-distribution perplexity on ban_clean_v6_val is reported and is NOT the
headline. phase10 established why in the strongest possible terms: that eval is
a random split of the same sources as training, and it ranks real_only_16x as
the best model in the programme (18.7) when on unseen Balinese the same
checkpoint is nearly the worst (1371.5, a 73x generalisation gap). Leading with
it is how the programme reached a conclusion it then had to reverse.

The headline here is OUT-OF-DISTRIBUTION perplexity on
dataset/eval/ban_nusax_test_clean: all 400 NusaX test items, verified by
phase08c to have zero overlap with our train or val splits -- unseen by
construction rather than by filtering, so absolute values are interpretable and
not just the ranking. Minimal-pair grammar is reported alongside as a second
quality signal that does not depend on perplexity at all.

The prediction restated in these terms: at 33.5M, mix_300M_real4x already beats
real_only_4x out of distribution (269.2 vs 328.9). If the advantage is real and
size-dependent, it should WIDEN at 125.6M and 182.2M, where 51.3M repeated
tokens is only 0.41 and 0.28 tokens per parameter.

Writes: experiments/results/phase07_model_size_sweep.json
"""
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))
import phase02o_mixing_curve as base  # noqa: E402

RESULTS = ROOT / "autoresearch/experiments/results/phase07_model_size_sweep.json"
MODEL_ROOT = ROOT / "autoresearch/exp/cache/phase07_models"
VOCAB = 16000

# name -> (dim, n_layers, n_heads, ffn)
SIZES = {
    "small": (512, 8, 8, 1376),
    "gpt2":  (768, 12, 12, 3072),
    "large": (768, 18, 12, 3072),
}
# recipe -> phase02o/phase02v data-cache directory name
RECIPES = {
    "real4x": "real_only_4x",
    "mix4x":  "mix_300M_real4x",
    # Arm C at 100M synthetic + real x4 -- the matched-budget control for phase52.
    # Only ever run explicitly via --only; it is not part of the size sweep grid.
    "mixC100_4x": "mix_100M_real4x",
    # phase52 matched-budget pair: identical ban_16k synthetic token budget,
    # differing only in which arm supplied the synthetic text.
    "mixA_m": "mix_armA_matched",
    "mixC_m": "mix_armC_matched",
    # Token-supply ceiling (#41): the whole cleaned Arm C corpus + real x4.
    "mixfull4x": "mix_full_real4x",
}
# Recipes excluded from the default size-sweep grid (run them with --only).
OFF_GRID = {"mixC100_4x", "mixA_m", "mixC_m", "mixfull4x"}
SEED = 42

# small/real4x and small/mix4x already exist from phase02v and phase02o.
ALREADY_MEASURED = {
    ("small", "real4x"): {"source": "phase02v real_only_4x", "ppl": 37.701,
                          "grammar": 0.9735, "ood_ppl": 328.9},
    ("small", "mix4x"): {"source": "phase02o mix_300M_real4x", "ppl": 40.019,
                         "grammar": 0.9605, "ood_ppl": 269.2},
}


OOD_SET = ROOT / "dataset/eval/ban_nusax_test_clean"


def ood_ppl(model_dir, tok):
    """Perplexity on the 400 verified-unseen NusaX test items.

    Reuses phase10's scorer so the numbers here are directly comparable to the
    33.5M results rather than being a second, subtly different implementation.
    Runs on GPU since it is called right after training, when the GPU is ours.
    """
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "autoresearch/experiments"))
    try:
        from phase10_ood_scoring import score as ood_score
        from datasets import load_from_disk
        from transformers import AutoModelForCausalLM
        import torch as _t
        if not OOD_SET.exists():
            return {"error": f"missing {OOD_SET}; run phase08c"}
        dev = "cuda" if _t.cuda.is_available() else "cpu"
        m = AutoModelForCausalLM.from_pretrained(str(model_dir)).to(dev).eval()
        nll, n = ood_score(m, tok, list(load_from_disk(str(OOD_SET))["text"]), device=dev)
        del m
        _t.cuda.empty_cache() if dev == "cuda" else None
        return {"ood_ppl": round(math.exp(nll), 2), "ood_tokens": n,
                "set": "ban_nusax_test_clean (400 items, unseen by construction)"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def n_params(dim, layers, ffn):
    """Tied embeddings, SwiGLU MLP (gate/up/down), RMSNorm."""
    return VOCAB * dim + layers * (4 * dim * dim + 3 * dim * ffn + 2 * dim) + dim


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return {
        "exp": "phase07_model_size_sweep",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("Is 33.5M capable of plausible Balinese, and does 'repetition "
                     "beats synthetic' survive at GPT-2 scale, where 13M real tokens "
                     "can no longer be repeated far enough?"),
        "prediction": ("if the synthetic verdict is size-conditional, the real4x-minus-"
                       "mix4x gap narrows or reverses as parameters grow"),
        "note": ("perplexity is a diagnostic here, not the headline: phase06 showed PPL "
                 "improving 2.2x from x4 to x16 repetition with zero grammar gain"),
        "sizes": {k: {"dim": v[0], "n_layers": v[1], "n_heads": v[2],
                      "intermediate_size": v[3], "params": n_params(v[0], v[1], v[3])}
                  for k, v in SIZES.items()},
        "already_measured": {f"{s}/{r}": d for (s, r), d in ALREADY_MEASURED.items()},
        "points": {},
    }


def save(r):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=2, ensure_ascii=False))


def train_one(name, data_dir, out_dir, dim, layers, heads, ffn):
    extra = ["--compact_blocks"] if os.environ.get("TRAIN_COMPACT_BLOCKS") == "1" else []
    # bigger models will not fit the 4060 Ti at batch 16 without gradient
    # checkpointing; keep the EFFECTIVE batch at 32 sequences by trading
    # per-device size against accumulation, so the optimisation is unchanged.
    per_dev, accum = (16, 2) if dim <= 512 else (8, 4)
    ckpt = [] if dim <= 512 else ["--gradient_checkpointing"]
    if not ckpt:
        ckpt = ["--no_gradient_checkpointing"]
    cmd = [base.PY, "train.py",
           "--tokenizer_path_or_id", base.TOKENIZER,
           "--train_dirs", data_dir, "--val_dirs", base.REAL_VAL,
           "--output_dir", str(out_dir), "--seq_len", str(base.SEQ_LEN),
           "--seed", str(SEED), "--num_train_epochs", "1.0",
           "--per_device_train_batch_size", str(per_dev),
           "--gradient_accumulation_steps", str(accum),
           "--per_device_eval_batch_size", "8",
           "--learning_rate", str(base.LR), "--warmup_ratio", str(base.WARMUP_RATIO),
           "--dim", str(dim), "--n_layers", str(layers),
           "--n_heads", str(heads), "--intermediate_size", str(ffn),
           "--save_strategy", "epoch", "--save_total_limit", "1",
           "--eval_strategy", "epoch", "--report_to", "none"] + ckpt + extra
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    log = MODEL_ROOT / f"{name}.trainlog"
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0, str(log)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None,
                    help="comma list of size/recipe, e.g. gpt2/real4x,gpt2/mix4x")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base.TOKENIZER)
    res = load_results()
    bpb_real = base.bytes_per_token(tok, base.REAL_VAL)
    save(res)

    # OFF_GRID recipes are excluded from the default grid but must stay reachable
    # via --only, so the exclusion applies only when --only is absent.
    todo = [(s, r) for s in SIZES for r in RECIPES]
    if args.only:
        want = set(args.only.split(","))
        todo = [(s, r) for s, r in todo if f"{s}/{r}" in want]
        unknown = want - {f"{s}/{r}" for s, r in todo}
        if unknown:
            raise SystemExit(f"--only names nothing runnable: {sorted(unknown)}")
    else:
        todo = [(s, r) for s, r in todo if r not in OFF_GRID]

    for size, recipe in todo:
        name = f"{size}__{recipe}"
        if (size, recipe) in ALREADY_MEASURED and not args.only:
            print(f"[{name}] already measured elsewhere, skipping", flush=True)
            continue
        if name in res["points"] and "primary" in res["points"][name]:
            print(f"[{name}] done, skipping", flush=True)
            continue
        dim, layers, heads, ffn = SIZES[size]
        data_dir = base.DATA_ROOT / RECIPES[recipe]
        if not (data_dir / "dataset_info.json").exists() and not (data_dir / "state.json").exists():
            print(f"[{name}] data dir {data_dir} missing -- run phase02v/phase02o first",
                  flush=True)
            continue
        print(f"=== {name}  ({n_params(dim, layers, ffn)/1e6:.1f}M params) ===", flush=True)

        out_dir = MODEL_ROOT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        rc, secs, log = train_one(name, str(data_dir), out_dir, dim, layers, heads, ffn)
        if rc != 0:
            res["points"][name] = {"failed": True, "log": log}
            save(res)
            print(f"  FAILED rc={rc}; see {log}", flush=True)
            continue

        prim = base.eval_ppl(out_dir, base.REAL_VAL, "real")
        mp = base.score_minimal_pairs(out_dir, name)
        ppl = prim.get("perplexity") or prim.get("ppl")
        # the number that actually decides this experiment
        ood = ood_ppl(out_dir, tok)
        res["points"][name] = {
            "size": size, "recipe": recipe,
            "params": n_params(dim, layers, ffn),
            "arch": {"dim": dim, "n_layers": layers, "n_heads": heads,
                     "intermediate_size": ffn},
            "train_seconds": round(secs, 1),
            "primary_indist": ({"ppl": ppl,
                                "bits_per_byte": round(math.log(ppl) / (bpb_real * math.log(2)), 4)}
                               if ppl else prim),
            "HEADLINE_ood": ood,
            "minimal_pairs": mp,
        }
        save(res)
        print(f"  OOD {ood.get('ood_ppl')}  (in-dist {ppl})  "
              f"grammar {mp.get('structural_acc')}", flush=True)
        for sub in out_dir.glob("checkpoint-*"):
            shutil.rmtree(sub, ignore_errors=True)

    print(f"\n{'point':22s}{'params':>10s}{'OOD ppl':>10s}{'in-dist':>9s}{'grammar':>10s}")
    print("  (OOD is the headline; in-dist is shown only to expose the divergence)")
    for (s, r), d in ALREADY_MEASURED.items():
        dim, layers, heads, ffn = SIZES[s]
        print(f"{s+'__'+r:22s}{n_params(dim,layers,ffn)/1e6:>9.1f}M"
              f"{d.get('ood_ppl', float('nan')):>10.1f}{d['ppl']:>9.1f}"
              f"{d['grammar']:>10.4f}   ({d['source']})")
    for name, d in res["points"].items():
        if d.get("failed"):
            continue
        g = (d.get("minimal_pairs") or {}).get("structural_acc")
        o = (d.get("HEADLINE_ood") or {}).get("ood_ppl")
        print(f"{name:22s}{d['params']/1e6:>9.1f}M{(o if o else float('nan')):>10.1f}"
              f"{d['primary_indist'].get('ppl', float('nan')):>9.1f}"
              f"{(g if g is not None else float('nan')):>10.4f}")
    print("PHASE07 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
