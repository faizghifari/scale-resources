"""Phase 02p: score a language model on the Balinese minimal-pair set.

This is the missing half of the Phase 02 "build eval suite" item. phase03a built
5,000 minimal pairs; nothing could consume them. This scores a model on them.

METHOD
For each pair, compute the model's total log-likelihood of the grammatical
sentence and of the minimally-perturbed ungrammatical one. The model is correct
when it assigns higher likelihood to the grammatical member. This is the
standard BLiMP protocol (Warstadt et al. 2020) and needs no fine-tuning, no
prompting and no generation -- it works on a raw pretrained LM, which is exactly
what this project produces.

TWO SCORES, because they disagree in an informative way
    sum_logprob   raw total log-likelihood. The BLiMP default.
    mean_logprob  per-token. Reported alongside because three of the five
                  perturbations here can change token count -- affix
                  substitution swaps affixes of different lengths, clitic
                  misuse can add a character, and preposition stranding moves a
                  token past a boundary that may re-segment. Where the two
                  metrics disagree for a phenomenon, the result is being driven
                  by length rather than grammar, and that is worth seeing rather
                  than averaging away.

PER-PHENOMENON UNIGRAM BASELINE -- read every score against this
A unigram model fitted on the training corpus (pure word frequency, ZERO
structure) was measured on this exact set, counting ties as 0.5:

    clitic_misuse                0.962   <- solvable WITHOUT grammar
    affix_substitution           0.940   <- solvable WITHOUT grammar
    function_word_substitution   0.791   <- largely confounded
    preposition_stranding        0.500   <- clean (100% ties: bag of words unchanged)
    word_order_swap              0.500   <- clean (100% ties)

Three of the five perturbations change which words are present, so word
frequency alone nearly solves them; a 97% score there is barely above a
bag-of-words model and is NOT evidence of grammatical competence. Only
word_order_swap and preposition_stranding leave the bag of words untouched,
which makes them immune to frequency and the only two phenomena here that test
structure.

CONSEQUENCE: never report the overall average alone -- it mixes two clean
phenomena with three confounded ones. Report per-phenomenon against the
baseline, and treat word_order_swap and preposition_stranding as the
discriminative subset for arm comparison.

VALIDITY CEILING
These pairs are rule-generated and have NOT been validated by a native speaker.
The 300-row sample at figures/phase03a_validation_sample.tsv exists for that
check. Until it is done, an accuracy of X here means "X of the pairs the rules
believe are minimal pairs", and the true grammatical accuracy is bounded by
whatever fraction of the `bad` side is genuinely ungrammatical. Report the two
numbers together or not at all.

Usage:
    python phase02p_score_minimal_pairs.py --model_path <dir> \
        [--tokenizer_path <dir>] [--pairs dataset/eval/ban_minimal_pairs] \
        [--limit N] [--tag NAME]

Writes: experiments/results/phase02p_minimal_pairs__<tag>.json
"""
import argparse
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS_DIR = ROOT / "autoresearch/experiments/results"
DEFAULT_PAIRS = str(ROOT / "dataset/eval/ban_minimal_pairs")

# measured: unigram LM on ban_clean_v5_train, ties counted as 0.5
UNIGRAM_BASELINE = {
    "affix_substitution": 0.940, "clitic_misuse": 0.962,
    "function_word_substitution": 0.791,
    "preposition_stranding": 0.500, "word_order_swap": 0.500,
}
# the only phenomena a frequency-only model cannot solve
STRUCTURAL = {"word_order_swap", "preposition_stranding"}


@torch.no_grad()
def score_batch(model, tok, texts, device, max_len=256, vocab_size=None):
    """-> (sum_logprob, n_scored_tokens) per text."""
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=max_len, add_special_tokens=False)
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    # Some tokenizers in this repo add <pad> at index vocab_size (e.g. 32000 for a
    # 32000-vocab model), which is one past the end of the embedding table and
    # triggers a device-side assert. Padded positions are masked out of the score
    # anyway, so any in-range id is safe here.
    if vocab_size is not None:
        ids = ids.clamp_max(vocab_size - 1)
    if ids.shape[1] < 2:
        return [(0.0, 0)] * len(texts)
    out = model(input_ids=ids, attention_mask=mask)
    logits = out.logits[:, :-1, :].float()
    tgt = ids[:, 1:]
    tgt_mask = mask[:, 1:]
    logprobs = torch.log_softmax(logits, dim=-1)
    tok_lp = logprobs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    tok_lp = tok_lp * tgt_mask
    sums = tok_lp.sum(dim=1).tolist()
    counts = tgt_mask.sum(dim=1).tolist()
    return list(zip(sums, [int(c) for c in counts]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--tokenizer_path", default=None)
    ap.add_argument("--pairs", default=DEFAULT_PAIRS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tag = args.tag or Path(args.model_path).name
    tok_path = args.tokenizer_path or args.model_path
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(tok_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model_path).to(args.device).eval()
    vocab_size = model.get_input_embeddings().weight.shape[0]
    print(f"model embedding rows: {vocab_size}, tokenizer len: {len(tok)}", flush=True)

    ds = load_from_disk(args.pairs)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    rows = list(ds)
    print(f"scoring {len(rows):,} pairs on {args.device}", flush=True)

    per = defaultdict(lambda: {"n": 0, "sum_correct": 0.0, "mean_correct": 0.0,
                               "margin_sum": 0.0, "ties": 0})
    for i in range(0, len(rows), args.batch_size):
        chunk = rows[i:i + args.batch_size]
        good = score_batch(model, tok, [r["good"] for r in chunk], args.device, vocab_size=vocab_size)
        bad = score_batch(model, tok, [r["bad"] for r in chunk], args.device, vocab_size=vocab_size)
        for r, (gs, gn), (bs, bn) in zip(chunk, good, bad):
            p = per[r["phenomenon"]]
            p["n"] += 1
            # ties count as 0.5 -- with identical bags of words a frequency-only
            # model ties on every pair, and scoring ties as losses would report
            # 0.036 where the honest number is 0.500
            if abs(gs - bs) < 1e-9:
                p["sum_correct"] += 0.5; p["ties"] += 1
            elif gs > bs:
                p["sum_correct"] += 1
            gm = gs / gn if gn else -1e9
            bm = bs / bn if bn else -1e9
            if abs(gm - bm) < 1e-12:
                p["mean_correct"] += 0.5
            elif gm > bm:
                p["mean_correct"] += 1
            p["margin_sum"] += (gs - bs)
        if (i + args.batch_size) % 1000 < args.batch_size:
            print(f"  {min(i+args.batch_size, len(rows)):,}/{len(rows):,}", flush=True)

    out = {
        "exp": "phase02p_score_minimal_pairs",
        "created": datetime.now(timezone.utc).isoformat(),
        "model": args.model_path, "tokenizer": tok_path, "pairs": args.pairs,
        "chance": 0.5,
        "validity_caveat": ("Pairs are rule-generated and NOT native-validated. "
                            "Accuracy here is bounded by the fraction of the `bad` side "
                            "that is genuinely ungrammatical; see "
                            "figures/phase03a_validation_sample.tsv."),
        "per_phenomenon": {}, "overall": {},
    }
    tn = ts = tm = 0
    for k, v in sorted(per.items()):
        out["per_phenomenon"][k] = {
            "n": v["n"],
            "acc_sum_logprob": round(v["sum_correct"] / v["n"], 4),
            "acc_mean_logprob": round(v["mean_correct"] / v["n"], 4),
            "mean_margin_sum_logprob": round(v["margin_sum"] / v["n"], 3),
            "tie_rate": round(v["ties"] / v["n"], 4),
            "unigram_baseline": UNIGRAM_BASELINE.get(k),
            "structural": k in STRUCTURAL,
        }
        tn += v["n"]; ts += v["sum_correct"]; tm += v["mean_correct"]
    out["overall"] = {"n": tn,
                      "acc_sum_logprob": round(ts / tn, 4) if tn else None,
                      "acc_mean_logprob": round(tm / tn, 4) if tn else None}
    sn = ss = 0
    for k, v in out["per_phenomenon"].items():
        if v["structural"]:
            sn += v["n"]; ss += v["acc_sum_logprob"] * v["n"]
    out["structural_only"] = {"n": sn, "acc_sum_logprob": round(ss / sn, 4) if sn else None,
                              "phenomena": sorted(STRUCTURAL),
                              "note": "the discriminative subset; unigram scores 0.500 on both"}
    out["elapsed_s"] = round(time.time() - t0, 1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    f = RESULTS_DIR / f"phase02p_minimal_pairs__{tag}.json"
    f.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(f"\n{'phenomenon':30s}{'n':>7s}{'acc(sum)':>10s}{'unigram':>9s}{'delta':>8s}{'struct':>8s}", flush=True)
    for k, v in out["per_phenomenon"].items():
        ub = v["unigram_baseline"]
        d = f"{v['acc_sum_logprob']-ub:+.3f}" if ub else "  n/a"
        print(f"{k:30s}{v['n']:>7,}{v['acc_sum_logprob']:>10.4f}{ub if ub else 0:>9.3f}{d:>8s}"
              f"{('YES' if v['structural'] else '-'):>8s}", flush=True)
    if sn:
        print(f"{'STRUCTURAL SUBSET':30s}{sn:>7,}{out['structural_only']['acc_sum_logprob']:>10.4f}"
              f"{0.500:>9.3f}{out['structural_only']['acc_sum_logprob']-0.5:>+8.3f}", flush=True)
    print(f"{'OVERALL':30s}{tn:>7,}{out['overall']['acc_sum_logprob']:>10.4f}"
          f"{out['overall']['acc_mean_logprob']:>11.4f}   (chance 0.5)", flush=True)
    print(f"-> {f}", flush=True)
    print("PHASE02P COMPLETE", flush=True)


if __name__ == "__main__":
    main()
