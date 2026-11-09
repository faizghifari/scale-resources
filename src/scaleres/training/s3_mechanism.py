#!/usr/bin/env python
"""S3 injection-mechanism harness: one target, one neighbour, one token budget, five cells.

Each cell changes only HOW neighbour text reaches training (axis B). The target
corpus, the neighbour corpus, the tokenizer, the model shape and the budget are the
same for every cell. Each cell writes manifest.json with the tokens each source
actually contributed, so "matched budget" is measured rather than assumed.

Cells
  target_only  target text only, repeated to the budget (the floor)
  concat       target + neighbour shuffled into one stream (the 42x control)
  altpar       target text + sentence pairs written as two-line documents
  staged       neighbour-only stage, then a target-only stage initialised from it
  merge        two branches from one shared init (target-only, neighbour-only),
               weights averaged
  cs_curr      three chained stages with a falling mix: code-switched only, then
               half code-switched / half target, then target only (arXiv 2411.02460).
               The code-switched pool is built from the 3-lang Cirebonese-Indonesian pairs
               by alternating clauses, so its second language is Indonesian, not Javanese.

Notes that matter for reading the results:
  * train.py shuffles its training set, so no cell relies on document order.
  * staged uses a fresh optimiser and LR schedule in stage 2 (init-from, not resume).
  * Budgets are counted in the training tokenizer's tokens over raw documents, before
    packing into seq_len blocks.
  * Evaluation is OOD perplexity on real held-out text (--eval), never the mixture's
    own validation split.

    python -m scaleres.training.s3_mechanism --cell concat --budget 2000000 \\
        --work <scratch dir> --tokenizer <tokenizer dir> \\
        --target dataset/cpt/cbn_expanded_v4_train --neighbour dataset/cpt/jav_clean_v3 \\
        --val dataset/cpt/cbn_expanded_v4_val --eval dataset/eval/cbn/ood_clean_v2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import torch
from datasets import Dataset, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

ROOT = Path(__file__).resolve().parents[3]
CELLS = ("target_only", "concat", "altpar", "staged", "merge", "cs_curr")
# Shape of the 42x run (models/Cirebonese-SmallLM-JavMix10x/config.json).
SHAPE = dict(dim=768, n_layers=16, n_heads=12, seq_len=512)
# Optimiser settings the 42x run used (its training_args.bin).
LR, WARMUP, WD, SEED = 2e-4, 0.02, 0.1, 42
BATCH, ACCUM = 2, 8  # 16 sequences x 512 tokens = 8,192 tokens per optimiser step
CHUNK = 2000  # documents tokenised per call when drawing a budget


def load_texts(path: str) -> list[str]:
    ds = load_from_disk(path)
    return [t for t in ds["text"] if t and t.strip()]


def take(texts: list[str], tok, budget: int, rng: random.Random, repeat: bool) -> dict:
    """Draw documents in random order until `budget` tokens; repeat the source if asked."""
    order = list(range(len(texts)))
    rng.shuffle(order)
    out, total, starts, i = [], 0, 1, 0
    while total < budget:
        if i == len(order):
            if not repeat:
                break  # source exhausted: the manifest records the shortfall
            rng.shuffle(order)
            i, starts = 0, starts + 1
        chunk = [texts[j] for j in order[i:i + CHUNK]]
        i += len(chunk)
        ids = tok(chunk, add_special_tokens=False)["input_ids"]
        for t, x in zip(chunk, ids):
            if total >= budget:
                break
            out.append(t)
            total += len(x)
    return {"texts": out, "tokens": total, "starts": starts,
            "shortfall": max(0, budget - total)}


def save_dataset(texts: list[str], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict({"text": texts}).save_to_disk(str(path))
    return str(path)


def make_init(tok_path: str, out: Path) -> str:
    """One shared step-0 initialisation, so a merge averages models that start together."""
    tok = AutoTokenizer.from_pretrained(tok_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(SEED)
    cfg = LlamaConfig(
        vocab_size=tok.vocab_size, hidden_size=SHAPE["dim"],
        intermediate_size=4 * SHAPE["dim"], num_hidden_layers=SHAPE["n_layers"],
        num_attention_heads=SHAPE["n_heads"], num_key_value_heads=SHAPE["n_heads"],
        max_position_embeddings=SHAPE["seq_len"], rope_theta=10000.0,
        rms_norm_eps=1e-5, tie_word_embeddings=True, use_cache=False,
    )
    model = AutoModelForCausalLM.from_config(cfg)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return str(out)


def run_train(name: str, data_dirs: list[str], val_dirs: list[str], tok_path: str,
              out: Path, init: str | None) -> dict:
    """One train.py run. Saves the FINAL weights (no best-checkpoint reload)."""
    cmd = [sys.executable, "-m", "scaleres.training.train",
           "--tokenizer_path_or_id", tok_path,
           "--train_dirs", ",".join(data_dirs), "--val_dirs", ",".join(val_dirs),
           "--output_dir", str(out), "--arch", "llama",
           "--dim", str(SHAPE["dim"]), "--n_layers", str(SHAPE["n_layers"]),
           "--n_heads", str(SHAPE["n_heads"]), "--seq_len", str(SHAPE["seq_len"]),
           "--num_train_epochs", "1", "--per_device_train_batch_size", str(BATCH),
           "--gradient_accumulation_steps", str(ACCUM),
           "--learning_rate", str(LR), "--warmup_ratio", str(WARMUP),
           "--weight_decay", str(WD), "--seed", str(SEED), "--fp16",
           "--eval_strategy", "steps", "--eval_steps", "100",
           "--save_steps", "1000000", "--no_load_best_model_at_end",
           "--disable_early_stopping", "--run_name", name]
    if init:
        cmd += ["--init_from_path_or_id", init]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    log = out.parent / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"[{name}] train.py exited {rc}; see {log}")
    return {"name": name, "out": str(out), "init": init, "log": str(log)}


@torch.no_grad()
def ood_perplexity(model_dir: str, tok_path: str, eval_dir: str) -> float:
    """Token-weighted perplexity on held-out text, truncated to seq_len per document."""
    tok = AutoTokenizer.from_pretrained(tok_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16).cuda().eval()
    nll, n = 0.0, 0
    for text in load_texts(eval_dir):
        ids = tok(text, add_special_tokens=False)["input_ids"][: SHAPE["seq_len"]]
        if len(ids) < 2:
            continue
        x = torch.tensor([ids], device="cuda")
        loss = model(input_ids=x, labels=x).loss.item()
        nll += loss * (len(ids) - 1)
        n += len(ids) - 1
    del model
    torch.cuda.empty_cache()
    return math.exp(nll / n)


def merge_weights(dir_a: str, dir_b: str, out: Path, tok_path: str) -> str:
    """Uniform average of two models that share an initialisation."""
    a = AutoModelForCausalLM.from_pretrained(dir_a, torch_dtype=torch.float32)
    b = AutoModelForCausalLM.from_pretrained(dir_b, torch_dtype=torch.float32)
    sb = b.state_dict()
    merged = {k: (v + sb[k]) / 2 if v.is_floating_point() else v
              for k, v in a.state_dict().items()}
    a.load_state_dict(merged)
    out.mkdir(parents=True, exist_ok=True)
    a.save_pretrained(out)
    AutoTokenizer.from_pretrained(tok_path, use_fast=True).save_pretrained(out)
    return str(out)


def build_exposure_cell(a, tok, rng, target, neigh) -> list[dict]:
    """Matched target exposure: every cell sees the target for exactly `budget` tokens.
    Neighbour, pair and code-switched material is added on top at ratio `neigh_ratio`,
    so total tokens differ between cells. This isolates the mechanism from exposure."""
    B, X = a.budget, int(a.budget * a.neigh_ratio)
    if a.cell == "target_only":
        return [{"sources": {"target": take(target, tok, B, rng, repeat=True)}}]
    if a.cell == "concat":
        return [{"sources": {"target": take(target, tok, B, rng, repeat=True),
                             "neighbour": take(neigh, tok, X, rng, repeat=False)}}]
    if a.cell == "altpar":
        return [{"sources": {"target": take(target, tok, B, rng, repeat=True),
                             "pairs": take(load_pairs(a.pairs), tok, X, rng, repeat=True)}}]
    if a.cell == "staged":
        return [
            {"sources": {"neighbour": take(neigh, tok, X, rng, repeat=False)}},
            {"sources": {"target": take(target, tok, B, rng, repeat=True)}},
        ]
    if a.cell == "merge":
        return [
            {"sources": {"target": take(target, tok, B, rng, repeat=True)}},
            {"sources": {"neighbour": take(neigh, tok, X, rng, repeat=False)}},
        ]
    if a.cell == "cs_curr":
        cs = build_cs_pool(a.pairs)
        return [
            {"sources": {"codeswitch": take(cs, tok, X // 2, rng, repeat=True)}},
            {"sources": {"codeswitch": take(cs, tok, X // 2, rng, repeat=True),
                         "target": take(target, tok, B // 2, rng, repeat=True)}},
            {"sources": {"target": take(target, tok, B - B // 2, rng, repeat=True)}},
        ]
    raise NotImplementedError(a.cell)


def build_cell(a, tok, rng) -> list[dict]:
    """Return the cell's data plan. Each entry names its sources and draws them."""
    B = a.budget
    target = load_texts(a.target)
    neigh = load_texts(a.neighbour)
    r = a.neigh_ratio
    if a.mode == "exposure":
        return build_exposure_cell(a, tok, rng, target, neigh)
    if a.cell == "target_only":
        return [{"sources": {"target": take(target, tok, B, rng, repeat=True)}}]
    if a.cell == "concat":
        t_budget = int(B / (1 + r))
        return [{"sources": {"target": take(target, tok, t_budget, rng, repeat=True),
                             "neighbour": take(neigh, tok, B - t_budget, rng, repeat=False)}}]
    if a.cell == "altpar":
        pairs = load_pairs(a.pairs)
        half = B // 2
        return [{"sources": {"target": take(target, tok, half, rng, repeat=True),
                             "pairs": take(pairs, tok, B - half, rng, repeat=True)}}]
    if a.cell == "staged":
        half = B // 2
        return [
            {"sources": {"neighbour": take(neigh, tok, half, rng, repeat=False)}},
            {"sources": {"target": take(target, tok, B - half, rng, repeat=True)}},
        ]
    if a.cell == "merge":
        return [
            {"sources": {"target": take(target, tok, B, rng, repeat=True)}},
            {"sources": {"neighbour": take(neigh, tok, B, rng, repeat=False)}},
        ]
    if a.cell == "cs_curr":
        cs = build_cs_pool(a.pairs)
        third = B // 3
        return [
            {"sources": {"codeswitch": take(cs, tok, third, rng, repeat=True)}},
            {"sources": {"codeswitch": take(cs, tok, third // 2, rng, repeat=True),
                         "target": take(target, tok, third - third // 2, rng, repeat=True)}},
            {"sources": {"target": take(target, tok, third, rng, repeat=True)}},
        ]
    raise NotImplementedError(f"cell {a.cell!r} is not implemented")


CLAUSE = re.compile(r"(?<=[,;:])\s+")


def build_cs_pool(path: str) -> list[str]:
    """Code-switched documents from parallel pairs: clause i comes from the source or
    the target side, alternating at random. Pairs whose clause counts disagree are
    skipped, since there is then no clause-level alignment to switch on."""
    rng = random.Random(SEED)
    ds = load_from_disk(path)
    pool = []
    for r in ds:
        cbn, ind = r.get("cirebonese") or "", r.get("indonesian") or ""
        a, b = CLAUSE.split(cbn.strip()), CLAUSE.split(ind.strip())
        if not a or len(a) != len(b):
            continue
        from_src = [rng.random() < 0.5 for _ in a]
        # Keep only documents that actually mix: pure-side documents are not switched.
        if any(from_src) and not all(from_src):
            pool.append(" ".join(x if f else y for x, y, f in zip(a, b, from_src)))
    return pool


def load_pairs(path: str) -> list[str]:
    """Sentence pairs as two-line documents: neighbour line, then target line.

    The pair file's columns decide the language of the second line. The default
    file (id_cbn_127k_filtered) is Indonesian -> translated text whose translated
    column reads as Javanese, so an alt-par cell built on it is not a Cirebonese cell.
    """
    ds = load_from_disk(path)
    return [f"{r['text']}\n{r['translated_text']}" for r in ds
            if r.get("text") and r.get("translated_text")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", required=True, choices=CELLS)
    ap.add_argument("--budget", type=int, required=True, help="training tokens, tokenizer-counted")
    ap.add_argument("--work", required=True, help="scratch directory for data, models and manifests")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--target", required=True, help="save_to_disk dir, the language under study")
    ap.add_argument("--neighbour", required=True, help="save_to_disk dir, the neighbour language")
    ap.add_argument("--pairs", default=str(ROOT / "dataset/parallel/2lang/id_cbn_127k_filtered"))
    ap.add_argument("--val", required=True, help="validation dir for train.py (the target's own val)")
    ap.add_argument("--eval", required=True, help="OOD held-out dir for perplexity")
    ap.add_argument("--neigh-ratio", dest="neigh_ratio", type=float, default=10.0,
                    help="neighbour tokens per target token in concat (42x run: 10)")
    ap.add_argument("--mode", choices=("total", "exposure"), default="total",
                    help="total: matched total tokens (target share varies). "
                         "exposure: matched target tokens, neighbour added on top at --neigh-ratio")
    ap.add_argument("--data-only", action="store_true", help="build data and manifest, skip training")
    a = ap.parse_args()

    work = Path(a.work) / a.cell
    work.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, use_fast=True)
    rng = random.Random(SEED)
    plan = build_cell(a, tok, rng)

    manifest = {"cell": a.cell, "mode": a.mode, "budget": a.budget, "tokenizer": a.tokenizer,
                "target": a.target, "neighbour": a.neighbour, "shape": SHAPE,
                "neigh_ratio": a.neigh_ratio, "stages": []}
    for si, stage in enumerate(plan):
        dirs, counts = [], {}
        for name, d in stage["sources"].items():
            counts[name] = {"tokens": d["tokens"], "starts": d["starts"], "shortfall": d["shortfall"]}
            dirs.append(save_dataset(d["texts"], work / f"data_{si}" / name))
        manifest["stages"].append({"sources": counts,
                                   "total_tokens": sum(c["tokens"] for c in counts.values())})
    (work / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))
    if a.data_only:
        return

    val = [a.val]
    if a.cell == "target_only" or a.cell == "concat" or a.cell == "altpar":
        out = work / "model"
        run_train(f"{a.cell}", list(dirs), val, a.tokenizer, out, None)
        final = str(out)
    elif a.cell in ("staged", "cs_curr"):
        # Chained stages: each stage starts from the previous stage's weights.
        init = None
        for si, stage in enumerate(manifest["stages"]):
            srcs = list(stage["sources"])
            dirs_si = [dirs_for(work, si, s) for s in srcs]
            out = work / ("model" if si == len(manifest["stages"]) - 1 else f"stage{si}")
            run_train(f"{a.cell}_s{si}", dirs_si, val, a.tokenizer, out, init)
            init = str(out)
        final = init
    elif a.cell == "merge":
        init = make_init(a.tokenizer, work / "init")
        run_train("merge_target", [dirs_for(work, 0, "target")], val, a.tokenizer, work / "branch_target", init)
        run_train("merge_neighbour", [dirs_for(work, 1, "neighbour")], val, a.tokenizer, work / "branch_neighbour", init)
        final = merge_weights(str(work / "branch_target"), str(work / "branch_neighbour"),
                              work / "model", a.tokenizer)

    result = {"final_model": final, "ood_ppl": ood_perplexity(final, a.tokenizer, a.eval)}
    if a.cell == "merge":
        result["parents_ood_ppl"] = {
            "target": ood_perplexity(str(work / "branch_target"), a.tokenizer, a.eval),
            "neighbour": ood_perplexity(str(work / "branch_neighbour"), a.tokenizer, a.eval),
        }
    manifest["result"] = result
    (work / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(result, indent=1))


def dirs_for(work: Path, stage: int, source: str) -> str:
    return str(work / f"data_{stage}" / source)


if __name__ == "__main__":
    main()
