"""Benchmark scores (MCQA / short-answer) for every from-scratch checkpoint.

Perplexity has carried every conclusion in this study so far, and section 2
argues at length that it measures the wrong thing. These benchmarks measure a
different wrong thing, but a more legible one: whether a model that has only
ever seen Cirebonese or Balinese text can answer a school-level question about
it.

Three tasks:
  MCQA-cbn   dataset/quiz/cbn_mcqa.json   1,389 items, 3 choices, grades 1-6
  MCQA-ban   dataset/quiz/bali_mcqa.json    471 items, 3 choices
  SQA-cbn    dataset/quiz/cbn_sqa.json      342 items, free-form short answer

MCQA delegates to the existing, already-validated eval_mcqa.py (label log-prob
scoring, no generation or parsing) so the numbers are comparable to any earlier
run of it. Short-answer is implemented here because no evaluator existed.

READ THE SCORES AGAINST THE RIGHT BASELINE, WHICH IS NOT "CHANCE". These are
33.5M-125.6M parameter models trained from scratch on 1-100M tokens of a single
language, with no instruction tuning and no exposure to a question-answer
format. Two baselines are computed per dataset and reported with every score:

  random          sum(1/n_choices)/N -- questions have 2-5 choices, not 3, so
                  this is 0.263 (cbn) / 0.254 (ban), NOT 0.333.
  majority-label  accuracy of always answering 'a'. 0.293 on both sets.

The majority-label baseline is the one that matters, because label log-prob
scoring lets a model score above random purely by having a prior over the label
tokens. Measured on gpt2/real_4x: it answers 'a' to 88.4% of questions and never
answers 'b' or 'd', scoring 0.290 against a 0.293 majority baseline. That is a
model expressing a token prior, not answering questions.

So: a score at or below majority-label means the benchmark is out of reach and
CANNOT rank checkpoints -- a floor effect looks exactly like "all recipes are
equivalent". Only differences whose 95% Wilson intervals separate, and which sit
above majority-label, are worth reading.
"""
import argparse
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase23_benchmarks.json"

CBN_TOK = str(ROOT / "models/tokenizers_v6/cbn_only_16k")
BAN_TOK = str(ROOT / "models/tokenizers_v6/ban_16k")
CBN_MODELS = ROOT / "autoresearch/exp/cache/phase21_models"
BAN_MODELS = ROOT / "autoresearch/exp/cache/phase07_models"

MCQA_CBN = ROOT / "dataset/quiz/cbn_mcqa.json"
MCQA_BAN = ROOT / "dataset/quiz/bali_mcqa.json"
SQA_CBN = ROOT / "dataset/quiz/cbn_sqa.json"

# Short-answer distractors are drawn from other gold answers at the same grade,
# so a distractor is always a plausible answer to SOME question at that level.
SQA_N_CHOICES = 4
SQA_SEED = 20260819


def mcqa_baselines(path):
    """Random and majority-label baselines, computed from the data.

    Random is NOT 1/3: questions carry 2-5 choices. Majority-label is the score
    of always answering the most common gold label, which is what a model with
    a label-token prior and no knowledge will approach.
    """
    from collections import Counter
    rows = json.loads(Path(path).read_text())
    n = len(rows)
    gold = Counter(r["answer"] for r in rows)
    rnd = sum(1.0 / len(r["choices"]["label"]) for r in rows) / n
    lbl, cnt = gold.most_common(1)[0]
    return {"n": n, "random": round(rnd, 4),
            "majority_label": round(cnt / n, 4), "majority_choice": lbl}


def wilson(k, n, z=1.96):
    """95% CI on a proportion. Printed with every score so a difference can be
    checked against noise instead of eyeballed."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# --------------------------------------------------------------------------
# MCQA: delegate to eval_mcqa.py
# --------------------------------------------------------------------------
def run_mcqa(model_dir, tokenizer, data_path, lang, tag):
    out_root = ROOT / "eval_mcqa"
    cmd = [str(ROOT / ".venv/bin/python"), str(ROOT / "eval_mcqa.py"),
           "--model_path_or_id", str(model_dir),
           "--tokenizer_path_or_id", tokenizer,
           "--data_path", str(data_path),
           "--lang", lang, "--report_to", "none",
           "--wandb_run_name", tag]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    if r.returncode != 0:
        return {"error": (r.stderr or r.stdout)[-600:]}
    # eval_mcqa writes eval_mcqa/<model_name>/<run_name>/summary.json
    hits = sorted(out_root.glob(f"*/{tag}/summary.json"),
                  key=lambda p: p.stat().st_mtime)
    if not hits:
        return {"error": "eval_mcqa produced no summary.json"}
    s = json.loads(hits[-1].read_text())
    acc = s.get("overall_accuracy")
    n = s.get("total_questions") or 0
    out = {"accuracy": acc, "n": n, "baselines": mcqa_baselines(data_path)}
    if acc is not None and n:
        lo, hi = wilson(round(acc * n), n)
        out["ci95"] = [round(lo, 4), round(hi, 4)]
    for key in ("per_grade_accuracy", "per_category_accuracy"):
        if key in s:
            out[key] = s[key]

    # Collapse diagnostic. Every checkpoint measured so far answers a SINGLE
    # letter to 88-100% of questions, and its accuracy is just how often that
    # letter is the gold answer -- so the MCQA "ranking" is really a ranking of
    # which letter each model happens to prefer. Recorded here so that reading
    # the results file is enough to see it, without re-deriving it from
    # details.jsonl.
    det = hits[-1].parent / "details.jsonl"
    if det.exists():
        from collections import Counter
        preds = Counter()
        for line in det.open():
            try:
                preds[json.loads(line)["pred"]] += 1
            except Exception:
                continue
        if preds:
            top, cnt = preds.most_common(1)[0]
            tot = sum(preds.values())
            out["collapse"] = {"top_pred": top,
                               "top_pred_share": round(cnt / tot, 4),
                               "distinct_preds": len(preds)}
    return out


# --------------------------------------------------------------------------
# Short-answer: rank the gold answer against same-grade distractors
# --------------------------------------------------------------------------
def build_sqa_items(path, n_choices=SQA_N_CHOICES, seed=SQA_SEED):
    raw = json.loads(Path(path).read_text())
    by_grade = {}
    for r in raw:
        golds = r["answer"] if isinstance(r["answer"], list) else [r["answer"]]
        golds = [str(g).strip() for g in golds if str(g).strip()]
        if not golds or not str(r.get("question", "")).strip():
            continue
        by_grade.setdefault(str(r.get("grade", "?")), []).append(
            {"question": r["question"].strip(), "gold": golds[0]})
    rng = random.Random(seed)
    items = []
    for grade, rows in by_grade.items():
        pool = list({x["gold"] for x in rows})
        if len(pool) < n_choices:
            continue
        for row in rows:
            distractors = [a for a in pool if a.lower() != row["gold"].lower()]
            rng.shuffle(distractors)
            choices = [row["gold"]] + distractors[: n_choices - 1]
            rng.shuffle(choices)
            items.append({"question": row["question"], "gold": row["gold"],
                          "choices": choices, "grade": grade})
    return items


@torch.no_grad()
def score_continuation(model, tok, device, prompt, cont):
    """Mean log-prob per token of `cont` following `prompt`.

    Length-normalised: candidate answers differ in length, and a raw sum would
    systematically prefer the shortest one regardless of content.
    """
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(cont, add_special_tokens=False)["input_ids"]
    if not c_ids:
        return -1e9
    ids = torch.tensor([p_ids + c_ids], device=device)
    logits = model(ids).logits[0].float()
    lp = F.log_softmax(logits[:-1], dim=-1)
    tgt = ids[0, 1:]
    tok_lp = lp[torch.arange(tgt.shape[0], device=device), tgt]
    return tok_lp[len(p_ids) - 1:].mean().item()


def run_sqa(model_dir, tokenizer, items, prompt_prefix, answer_cue):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir)).to(device).eval()
    correct = 0
    per_grade = {}
    for it in items:
        prompt = f"{prompt_prefix}\n{it['question']}\n{answer_cue}"
        scores = [score_continuation(model, tok, device, prompt, c)
                  for c in it["choices"]]
        pred = it["choices"][int(max(range(len(scores)), key=lambda i: scores[i]))]
        ok = pred.strip().lower() == it["gold"].strip().lower()
        correct += ok
        g = per_grade.setdefault(it["grade"], [0, 0])
        g[0] += ok
        g[1] += 1
    del model
    torch.cuda.empty_cache()
    n = len(items)
    lo, hi = wilson(correct, n)
    return {"accuracy": correct / n if n else None, "n": n,
            "ci95": [round(lo, 4), round(hi, 4)],
            "chance": 1.0 / SQA_N_CHOICES,
            "by_grade": {k: {"accuracy": v[0] / v[1], "n": v[1]}
                         for k, v in sorted(per_grade.items())}}


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["cbn", "ban", "both"], default="both")
    ap.add_argument("--only", default=None, help="comma-separated checkpoint names")
    args = ap.parse_args()

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {
        "exp": "phase23_benchmarks",
        "note": ("Compare against majority_label, not against 1/3. Questions "
                 "carry 2-5 choices, so random is 0.263 (cbn) / 0.254 (ban), "
                 "and always answering 'a' scores 0.293 on both. A score at or "
                 "below majority_label means the benchmark is out of reach for "
                 "models this size -- it cannot rank checkpoints, and a floor "
                 "effect is indistinguishable from 'all recipes are equal'."),
        "baselines": {"mcqa_cbn": mcqa_baselines(MCQA_CBN),
                      "mcqa_ban": mcqa_baselines(MCQA_BAN),
                      "sqa_cbn": {"random": round(1.0 / SQA_N_CHOICES, 4)}},
        "models": {}}
    want = set(args.only.split(",")) if args.only else None

    jobs = []
    if args.lang in ("cbn", "both"):
        for d in sorted(CBN_MODELS.glob("*/")):
            if (d / "config.json").exists():
                jobs.append(("cbn", d))
    if args.lang in ("ban", "both"):
        for d in sorted(BAN_MODELS.glob("*/")):
            if (d / "config.json").exists():
                jobs.append(("ban", d))

    sqa_items = build_sqa_items(SQA_CBN)
    print(f"short-answer items: {len(sqa_items)} "
          f"({SQA_N_CHOICES}-way, chance {1/SQA_N_CHOICES:.1%})\n", flush=True)

    for lang, mdir in jobs:
        name = f"{lang}:{mdir.name}"
        if want and mdir.name not in want:
            continue
        if name in out["models"]:
            print(f"{name}: cached, skipping", flush=True)
            continue
        print(f"=== {name} ===", flush=True)
        rec = {}
        if lang == "cbn":
            rec["mcqa"] = run_mcqa(mdir, CBN_TOK, MCQA_CBN, "cirebon",
                                   f"p23_{mdir.name}")
            rec["sqa"] = run_sqa(mdir, CBN_TOK, sqa_items,
                                 "Wangsulana pitakon iki!", "Wangsulan: ")
        else:
            rec["mcqa"] = run_mcqa(mdir, BAN_TOK, MCQA_BAN, "bali",
                                   f"p23_{mdir.name}")
        for task, r in rec.items():
            if "error" in r:
                print(f"  {task}: ERROR {r['error'][:200]}", flush=True)
            else:
                ci = r.get("ci95", [0, 0])
                print(f"  {task}: {r['accuracy']:.4f}  n={r['n']}  "
                      f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]", flush=True)
        out["models"][name] = rec
        RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print("\nPHASE23 SUMMARY")
    print(f"{'model':34s} {'MCQA':>8s} {'SQA':>8s}")
    for name, rec in sorted(out["models"].items()):
        m = rec.get("mcqa", {}).get("accuracy")
        s = rec.get("sqa", {}).get("accuracy")
        # Format first, THEN pad: format(None, '>8') raises, so the width spec
        # cannot be applied to the ternary's result.
        ms = "  —" if m is None else f"{m:.4f}"
        ss = "  —" if s is None else f"{s:.4f}"
        print(f"{name:34s} {ms:>8} {ss:>8}")
    print("PHASE23 COMPLETE")


if __name__ == "__main__":
    main()
