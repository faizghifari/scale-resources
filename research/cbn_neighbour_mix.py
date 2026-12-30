"""S119 -- Cirebonese real + synthetic + real-Javanese mixtures, on the CLEAN floor.

WHY THIS EXISTS. The best Cirebonese model on record is phase21's mixC_400M_jav
(real x4 + Arm C 400M + all real Javanese, OOD 116.97 +- 1.66, 3 seeds). But it was
trained on cbn_expanded_v4_train and scored on cbn_ood_clean, and both were later
invalidated: the eval set is mostly Indonesian (F52) and the real train/val splits
were never disjoint (F56). So "neighbour + synthetic is the best recipe" has never
been measured on real Cirebonese. This re-runs the recipe on the clean floor
(cbn_train_disjoint -> ood_clean_v2) and adds the new Llama-SEA-LION corpus (F85).

Model, tokenizer and optimiser are phase21's gpt2 cell unchanged (125.6M params,
cbn_only_16k, seq 512, lr 6e-4, eff. batch 32, 1 epoch), so the only things that
differ from the recorded 116.97 are the real data and the eval.

CORRECTION (2026-09-14): Arm C's Cirebonese column is Javanese (F54/F58), so the
recorded recipe was a Javanese-transfer result. The 400M Arm C cells were stopped and
the grid now uses only real Cirebonese, real Javanese and the Llama-SEA-LION corpus.

Cells (tokens counted exactly in cbn_only_16k):
  R4        real x4                                   floor
  R4_J1     real x4 + Javanese                        neighbour only
  L_J0      real x4 + Llama-SEA-LION (all)            new synthetic, no neighbour
  L_J1      real x4 + Llama-SEA-LION (all) + Jav      new synthetic + neighbour
  L_J2      real x4 + L + Javanese x2                 neighbour dose
  L2_J1     real x4 + L x2 + Javanese                 is more synthetic worth generating?
  R8_L_J1   real x8 + L + Javanese                    real dose
  CmL_J1    real x4 + Arm C matched to L + Jav        synthetic Cirebonese vs synthetic Javanese
  (C400_J0/J1/J2, CL400_J1: stopped, see CELLS)

Arm C is selected by phase21's exact walk (seed-42 shuffle, post-hoc filter, stop at
budget), so CmL_J1 < CL400_J1 < C400_J* are NESTED prefixes of one ordering: a
difference between them is quantity, not a different sample.

Every component is decontaminated against ood_clean_v2 (any document sharing a word
10-gram with an eval document is dropped) and the counts are recorded.

Usage:
  build  --cells ...            (CPU; writes DATA_ROOT/<cell>)
  train  --cell X --seed N      (one GPU; trains then scores)
  score  --model DIR            (scores a checkpoint on both eval sets)
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("S119_ROOT", "/home/haznitrama/scale-resources"))
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

PY = os.environ.get("S119_PY", str(ROOT / ".venv/bin/python"))
TOKENIZER = str(ROOT / "models/tokenizers_v6/cbn_only_16k")
REAL_TRAIN = str(ROOT / "dataset/cpt/cbn_train_disjoint")
EVAL_CLEAN = ROOT / "dataset/eval/cbn/ood_clean_v2"       # headline
EVAL_LEGACY = ROOT / "dataset/eval/cbn/ood_clean"         # F52-contaminated; continuity only
ARMC = str(ROOT / "dataset/parallel/synthetic_clean")
ARMC_SPLIT, ARMC_COL = "clean_v1", "cirebonese"
LSYN = ROOT / "dataset/synthetic_clean/cbn_100M_llamasealion/clean.jsonl"
JAV_TRAIN = str(ROOT / "dataset/cpt/jav_clean_v3")

DATA_ROOT = Path(os.environ.get("S119_DATA", ROOT / "autoresearch/exp/cache/s119_data"))
MODEL_ROOT = Path(os.environ.get("S119_MODELS", ROOT / "models/S119"))
RESULTS_DIR = Path(os.environ.get("S119_RESULTS", ROOT / "autoresearch/experiments/results/s119"))

SEQ_LEN, LR, WARMUP_RATIO, SEED = 512, 6e-4, 0.02, 42
DIM, LAYERS, HEADS, FFN, PARAMS = 768, 12, 12, 3072, 125_600_000
NGRAM = 10
ARMC_400M = 400_000_000

# TRANSFER PARTS. The local box reaches stew at ~2 MB/s, so ~10 GB of assembled
# cells cannot cross. `export` writes each COMPONENT once, decontaminated and
# gzipped (Arm C already walked and cut to 400M); `build` with S119_PARTS set reads
# those instead of the original sources and assembles the cells on the remote host.
PARTS = os.environ.get("S119_PARTS")

# cell -> (armc budget, L repeats, javanese repeats, real repeats). Arm C budgets
# that depend on L's measured size are resolved at build time ("L" = match L,
# "400-L" = remainder).
#
# ARM C IS JAVANESE (F54/F58: 494 of 1,544,286 clean_v1 Cirebonese rows pass s_disc).
# The four 400M Arm C cells were stopped on 2026-09-14 for that reason and are kept
# here only so their partial runs stay reproducible. CmL_J1 is kept deliberately: at
# matched tokens it reads as new synthetic CIREBONESE vs synthetic JAVANESE.
CELLS = {
    "R4":       (0,          0, 0, 4),
    "R4_J1":    (0,          0, 1, 4),
    "C400_J0":  (ARMC_400M,  0, 0, 4),   # stopped
    "C400_J1":  (ARMC_400M,  0, 1, 4),   # stopped
    "C400_J2":  (ARMC_400M,  0, 2, 4),   # stopped
    "L_J0":     (0,          1, 0, 4),
    "L_J1":     (0,          1, 1, 4),
    "CmL_J1":   ("L",        0, 1, 4),
    "CL400_J1": ("400-L",    1, 1, 4),   # stopped
    # NEW-DATA-ONLY follow-ups (real Cirebonese, real Javanese, Llama-SEA-LION only)
    "L_J2":     (0,          1, 2, 4),   # neighbour dose on top of new synthetic
    "L2_J1":    (0,          2, 1, 4),   # synthetic repeated x2: is more synthetic worth generating?
    "R8_L_J1":  (0,          1, 1, 8),   # real dose
}


def ngrams(text):
    w = text.split()
    return {" ".join(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1)}


def eval_ngrams():
    from datasets import load_from_disk
    s = set()
    for t in load_from_disk(str(EVAL_CLEAN))["text"]:
        s |= ngrams(t)
    return s


def leaks(text, ev):
    w = text.split()
    return any(" ".join(w[i:i + NGRAM]) in ev for i in range(len(w) - NGRAM + 1))


def read_part(name):
    import gzip
    from datasets import Dataset
    with gzip.open(Path(PARTS) / f"{name}.jsonl.gz", "rt", encoding="utf-8") as fh:
        texts = [json.loads(line)["text"] for line in fh]
    return Dataset.from_dict({"text": texts})


def part_meta(name):
    return json.loads((Path(PARTS) / f"{name}.meta.json").read_text())


def cache_path(name):  # noqa: E302
    return DATA_ROOT / "_parts" / name


def load_l(tok, ev):
    """All Llama-SEA-LION docs that pass the same post-hoc filter as Arm C."""
    from datasets import Dataset, load_from_disk
    if PARTS:
        return read_part("L"), part_meta("L")
    p = cache_path("L")
    if (p / "state.json").exists():
        ds = load_from_disk(str(p))
        return ds, json.loads((p / "s119_meta.json").read_text())
    from posthoc_filter import PosthocFilter
    pf = PosthocFilter()
    texts, n_in, n_leak, n_pf = [], 0, 0, 0
    with open(LSYN, encoding="utf-8") as fh:
        for line in fh:
            t = json.loads(line).get("text") or ""
            n_in += 1
            if not t or not pf.ok(t):
                n_pf += 1
                continue
            if leaks(t, ev):
                n_leak += 1
                continue
            texts.append(t)
    ds = Dataset.from_dict({"text": texts})
    tot = count_tok(tok, ds)
    ds.save_to_disk(str(p))
    meta = {"docs_in": n_in, "posthoc_dropped": n_pf, "eval_leak_dropped": n_leak,
            "docs": len(texts), "tokens": tot}
    (p / "s119_meta.json").write_text(json.dumps(meta, indent=2))
    pf.report("L")
    print(f"  [L] {meta}", flush=True)
    return ds, meta


def armc_walk(tok, ev, budget):
    """phase21's exact Arm C walk, plus eval decontamination. Returns indices.

    The walk to the LARGEST budget is done once and cached with per-document token
    lengths. A smaller budget is then the prefix up to the first document that
    would overflow it -- identical to walking again with that budget, because the
    order, filter and stopping rule are the same.
    """
    from datasets import load_from_disk
    if PARTS:
        ds = read_part("ARMC400").rename_column("text", ARMC_COL)
        w = part_meta("ARMC400")
        w["idx"] = list(range(len(ds)))
    cp = cache_path("ARMC_walk.json")
    if PARTS:
        pass
    elif cp.exists():
        ds = load_from_disk(ARMC)[ARMC_SPLIT]
        w = json.loads(cp.read_text())
    else:
        ds = load_from_disk(ARMC)[ARMC_SPLIT]
        from posthoc_filter import PosthocFilter
        pf = PosthocFilter()
        order = list(range(len(ds)))
        random.Random(SEED).shuffle(order)
        idx, lens, tot, n_leak = [], [], 0, 0
        for s in range(0, len(order), 20000):
            idxs = sorted(order[s:s + 20000])
            chunk = ds.select(idxs)
            pairs = [(i, t) for i, t in zip(idxs, chunk[ARMC_COL]) if t and pf.ok(t)]
            clean = []
            for i, t in pairs:
                if leaks(t, ev):
                    n_leak += 1
                else:
                    clean.append((i, t))
            if not clean:
                continue
            ls = [len(x) for x in tok([t for _, t in clean], add_special_tokens=False)["input_ids"]]
            stop = False
            for (i, _t), ln in zip(clean, ls):
                if tot + ln > ARMC_400M:
                    stop = True
                    break
                idx.append(i)
                lens.append(ln)
                tot += ln
            print(f"  [arm C walk] {tot:,} tok", flush=True)
            if stop or tot >= ARMC_400M:
                break
        pf.report("arm C")
        w = {"idx": idx, "lens": lens, "eval_leak_dropped_upto_400M": n_leak}
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(w))
    kept, tot = [], 0
    for i, ln in zip(w["idx"], w["lens"]):
        if tot + ln > budget:
            break
        kept.append(i)
        tot += ln
    return ds, kept, tot, w["eval_leak_dropped_upto_400M"]


def count_tok(tok, ds):
    tot = 0
    for i in range(0, len(ds), 20000):
        tot += sum(len(x) for x in tok(ds[i:i + 20000]["text"], add_special_tokens=False)["input_ids"])
    return tot


def build(cell, tok, ev):
    from datasets import concatenate_datasets, load_from_disk
    out = DATA_ROOT / cell
    if (out / "state.json").exists():
        print(f"[{cell}] reusing", flush=True)
        return
    armc_budget, l_rep, jav_rep, real_rep = CELLS[cell]
    meta = {"cell": cell, "built": datetime.now(timezone.utc).isoformat()}

    if PARTS:
        real = read_part("real")
    else:
        real = load_from_disk(REAL_TRAIN)
        real = real.remove_columns([c for c in real.column_names if c != "text"])
    real_leak = sum(leaks(t, ev) for t in real["text"])
    if real_leak:
        raise SystemExit(f"[{cell}] cbn_train_disjoint shares 10-grams with ood_clean_v2 "
                         f"in {real_leak} docs -- F56 says this must be 0")
    parts = [real] * real_rep
    real_tok = count_tok(tok, real)
    meta["real"] = {"docs": len(real), "tokens": real_tok, "repeats": real_rep}
    total_tok = real_tok * real_rep

    l_tokens = 0
    if l_rep or armc_budget in ("L", "400-L"):
        lds, lmeta = load_l(tok, ev)
        l_tokens = lmeta["tokens"]
        if l_rep:
            parts += [lds] * l_rep
            meta["L"] = dict(lmeta, repeats=l_rep)
            total_tok += l_tokens * l_rep

    if armc_budget == "L":
        armc_budget = l_tokens
    elif armc_budget == "400-L":
        armc_budget = ARMC_400M - l_tokens
    if armc_budget:
        ds, kept, tot, n_leak = armc_walk(tok, ev, armc_budget)
        sel = ds.select(kept)
        sel = sel.remove_columns([c for c in sel.column_names if c != ARMC_COL])
        parts.append(sel.rename_column(ARMC_COL, "text"))
        meta["armc"] = {"budget": armc_budget, "docs": len(kept), "tokens": tot,
                        "eval_leak_dropped_in_walk": n_leak}
        total_tok += tot
        print(f"[{cell}] Arm C {len(kept):,} docs {tot:,} tok (budget {armc_budget:,}), "
              f"leak-dropped {n_leak}", flush=True)

    if jav_rep:
        jp = cache_path("JAV")
        if PARTS:
            jav, jmeta = read_part("JAV"), part_meta("JAV")
        elif (jp / "state.json").exists():
            jav = load_from_disk(str(jp))
            jmeta = json.loads((jp / "s119_meta.json").read_text())
        else:
            jav = load_from_disk(JAV_TRAIN)
            jav = jav.remove_columns([c for c in jav.column_names if c != "text"])
            flags = [leaks(t, ev) for t in jav["text"]]
            n_leak = sum(flags)
            if n_leak:
                jav = jav.select([i for i, f in enumerate(flags) if not f])
            jav.save_to_disk(str(jp))
            jmeta = {"docs": len(jav), "eval_leak_dropped": n_leak, "tokens": count_tok(tok, jav)}
            (jp / "s119_meta.json").write_text(json.dumps(jmeta))
        parts += [jav] * jav_rep
        meta["jav"] = dict(jmeta, repeats=jav_rep)
        total_tok += jmeta["tokens"] * jav_rep
        print(f"[{cell}] Javanese {len(jav):,} docs x{jav_rep} (leak-dropped {jmeta['eval_leak_dropped']})",
              flush=True)

    combined = concatenate_datasets(parts).shuffle(seed=SEED + 1)
    tot = total_tok
    meta["total_docs"], meta["total_tokens"] = len(combined), tot
    meta["tokens_per_param"] = round(tot / PARAMS, 3)
    combined.save_to_disk(str(out))
    (out / "s119_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{cell}] DONE {len(combined):,} docs, {tot:,} tokens", flush=True)


def export(out_dir):
    """Write every component once, gzipped, for assembly on another host."""
    import gzip
    from datasets import load_from_disk
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def dump(name, texts, meta):
        n = 0
        with gzip.open(out / f"{name}.jsonl.gz", "wt", encoding="utf-8", compresslevel=6) as fh:
            for t in texts:
                fh.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                n += 1
        (out / f"{name}.meta.json").write_text(json.dumps(meta))
        print(f"[export] {name}: {n:,} docs", flush=True)

    real = load_from_disk(REAL_TRAIN)
    dump("real", real["text"], {"docs": len(real)})
    lp = cache_path("L")
    dump("L", load_from_disk(str(lp))["text"], json.loads((lp / "s119_meta.json").read_text()))
    jp = cache_path("JAV")
    dump("JAV", load_from_disk(str(jp))["text"], json.loads((jp / "s119_meta.json").read_text()))
    w = json.loads(cache_path("ARMC_walk.json").read_text())
    ds = load_from_disk(ARMC)[ARMC_SPLIT]

    def armc_texts():
        for s in range(0, len(w["idx"]), 20000):
            for t in ds.select(w["idx"][s:s + 20000])[ARMC_COL]:
                yield t
    dump("ARMC400", armc_texts(), {"lens": w["lens"],
                                   "eval_leak_dropped_upto_400M": w["eval_leak_dropped_upto_400M"]})
    import hashlib
    sums = {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in sorted(out.glob("*.gz"))}
    (out / "MD5SUMS.json").write_text(json.dumps(sums, indent=2))
    print("[export] done", sums, flush=True)


def score(model_dir, dataset_dir, tok):
    """phase21's estimator verbatim, so numbers are comparable to the 116.97 row."""
    import torch
    from datasets import load_from_disk
    from transformers import AutoModelForCausalLM
    ds = load_from_disk(str(dataset_dir))
    model = AutoModelForCausalLM.from_pretrained(str(model_dir)).cuda().eval()
    nll, n_tok = 0.0, 0
    with torch.no_grad():
        for t in ds["text"]:
            ids = tok(t, add_special_tokens=False, truncation=True, max_length=SEQ_LEN)["input_ids"]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids]).cuda()
            n = len(ids) - 1
            nll += model(x, labels=x).loss.item() * n
            n_tok += n
    del model
    torch.cuda.empty_cache()
    return round(math.exp(nll / n_tok), 2), n_tok


def train(cell, seed, tok):
    name = f"{cell}__s{seed}"
    data = DATA_ROOT / cell
    out = MODEL_ROOT / name
    res_file = RESULTS_DIR / f"{name}.json"
    if res_file.exists():
        print(f"[{name}] already scored", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "scaleres.training.train",
           "--tokenizer_path_or_id", TOKENIZER,
           "--train_dirs", str(data), "--val_dirs", str(EVAL_CLEAN),
           "--output_dir", str(out), "--seq_len", str(SEQ_LEN),
           "--seed", str(seed), "--num_train_epochs", "1.0",
           "--per_device_train_batch_size", "8", "--gradient_accumulation_steps", "4",
           "--per_device_eval_batch_size", "8",
           "--learning_rate", str(LR), "--warmup_ratio", str(WARMUP_RATIO),
           "--dim", str(DIM), "--n_layers", str(LAYERS), "--n_heads", str(HEADS),
           "--intermediate_size", str(FFN),
           "--save_strategy", "steps", "--save_steps", "2000", "--save_total_limit", "1",
           "--resume_from_checkpoint", "--no_load_best_model_at_end",
           "--eval_strategy", "epoch", "--report_to", "none", "--disable_early_stopping",
           "--compact_blocks", "--gradient_checkpointing"]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), WANDB_DISABLED="true")
    t0 = time.time()
    with open(out / "train.log", "a") as fh:
        rc = subprocess.call(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    secs = time.time() - t0
    if rc != 0:
        print(f"[{name}] TRAIN FAILED rc={rc}", flush=True)
        return rc
    clean, clean_tok = score(out, EVAL_CLEAN, tok)
    legacy, legacy_tok = score(out, EVAL_LEGACY, tok)
    meta = json.loads((data / "s119_meta.json").read_text())
    r = {"cell": cell, "seed": seed, "train_seconds": round(secs, 1),
         "HEADLINE_ood_clean_v2": {"ppl": clean, "tokens": clean_tok},
         "legacy_ood_clean_F52": {"ppl": legacy, "tokens": legacy_tok},
         "data": meta, "host": os.uname().nodename,
         "finished": datetime.now(timezone.utc).isoformat()}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res_file.write_text(json.dumps(r, indent=2))
    print(f"[{name}] clean {clean}  legacy {legacy}  ({secs/3600:.2f} h)", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "export", "train", "score"])
    ap.add_argument("--out")
    ap.add_argument("--cells", nargs="*", default=list(CELLS))
    ap.add_argument("--cell")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--model")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    if a.mode == "build":
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        (DATA_ROOT / "_parts").mkdir(exist_ok=True)
        ev = eval_ngrams()
        print(f"eval 10-grams: {len(ev):,}", flush=True)
        for c in a.cells:
            build(c, tok, ev)
    elif a.mode == "export":
        export(a.out)
    elif a.mode == "train":
        sys.exit(train(a.cell, a.seed, tok))
    else:
        for ds in (EVAL_CLEAN, EVAL_LEGACY):
            print(ds.name, score(Path(a.model), ds, tok), flush=True)


if __name__ == "__main__":
    main()
